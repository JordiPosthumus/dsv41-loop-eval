#!/bin/bash
# Full-Resolution vLLM Looped Evaluation Runner for DeepSeek-V4.1-Flash-1017 (4x >=94GB GPUs):
#   - Enforces >= 4 GPUs, >= 90 GiB VRAM/GPU (e.g. 4x RTX PRO 6000 96GB or 4x H100 NVL 94GB), >= 215 GiB host RAM.
#   - Gate 0: Bitwise greedy identity check proving T=1 == T=2 (zero-gate/zero-LoRA).
#   - Runs single overlapped batch over lcb_all33.txt (smoke4 + lcb_v6_20 + R13 = 33 unique IDs) at concurrency=12
#     so the 30k-token straggler latency floor is paid once per arm rather than 3x sequentially.
#   - Records Host, Hardware, Engine, Concurrency, Pass@1, Cap Hits, Tokens, Wall Time, and Tok/s per subset.
set -euo pipefail

W=${W:-/workspace/vllm_eval}
M=${M:-/workspace/hf_model}
R=${R:-$W/results}
CK=${CK:-$W/ckpt_r4bp200}
PROBLEMS=${PROBLEMS:-$W/bundle/problems_subset.jsonl}
CAP_MIN=${CAP_MIN:-105}
T_START=$(date +%s)
SRV_PID=

log() { echo "$(date '+%F %T') [vllm-eval] $*"; }
stop_server() {
  if [ -n "${SRV_PID:-}" ] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill -TERM "$SRV_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
    kill -KILL "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
  SRV_PID=
}
trap stop_server EXIT INT TERM

mkdir -p "$R/logs"
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
RAM_GB=$(free -g | awk '/Mem:/ {print $2}')
CG_BYTES=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
if [ "$CG_BYTES" != "max" ] && [ -n "$CG_BYTES" ]; then CG_GB=$(( CG_BYTES / 1073741824 )); else CG_GB=$RAM_GB; fi

[ "$NGPU" -ge 4 ] || { log "FATAL: need >= 4 GPUs, got $NGPU"; exit 2; }
[ "$VRAM_MIB" -ge 90000 ] || { log "FATAL: need >= 94GB/GPU (90000 MiB), got ${VRAM_MIB}MiB"; exit 2; }
[ "$CG_GB" -ge 215 ] || { log "FATAL: need >= 215GB cgroup RAM for Engram offload, got ${CG_GB}GB"; exit 2; }

export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_USE_RUST_FRONTEND=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_BUFFSIZE=1048576
export NCCL_NVLS_ENABLE=0
export TORCH_NCCL_AVOID_RECORD_STREAMS=1

# DeepGEMM's C++ JIT (used by DSv4.1 sparse MLA indexer) asserts nvcc >= 12.9 in CUDA_HOME.
# If /usr/local/cuda is 12.8 (e.g. cu1281 container), assemble CUDA_HOME from pip CUDA >= 12.9 packages.
if ! nvcc --version 2>/dev/null | grep -qE 'release (12\.9|1[3-9]\.)'; then
  python - "$W/cuda_home" <<'PY'
import pathlib, shutil, site, subprocess, sys
cuda_home = pathlib.Path(sys.argv[1])
if cuda_home.exists():
    shutil.rmtree(cuda_home)
for sub in ("bin", "include", "lib64"):
    (cuda_home / sub).mkdir(parents=True, exist_ok=True)
(cuda_home / "lib").symlink_to("lib64")
roots, nvcc_roots = [], []
for sp_str in site.getsitepackages():
    nv = pathlib.Path(sp_str) / "nvidia"
    if not nv.is_dir(): continue
    for nb in sorted(nv.rglob("bin/nvcc"), reverse=True):
        nvcc_roots.append(nb.parent.parent)
    for d in sorted(nv.iterdir()):
        if d.is_dir():
            roots.append(d)
            for sub in sorted(d.iterdir()):
                if sub.is_dir() and sub.name not in ("bin", "include", "lib", "lib64", "nvvm", "share"):
                    roots.append(sub)
ordered = nvcc_roots + [r for r in roots if r not in nvcc_roots]
def merge(src, dst, copy_files=False):
    if not src.is_dir(): return
    for it in src.rglob("*"):
        t = dst / it.relative_to(src)
        if it.is_dir(): t.mkdir(parents=True, exist_ok=True)
        elif not t.exists() and not t.is_symlink():
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(it, t) if (copy_files and not it.is_symlink()) else t.symlink_to(it.resolve())
for r in ordered:
    merge(r / "bin", cuda_home / "bin", copy_files=True)
    if (r / "nvvm").is_dir() and not (cuda_home / "nvvm").exists():
        (cuda_home / "nvvm").symlink_to((r / "nvvm").resolve())
    merge(r / "include", cuda_home / "include")
    merge(r / "lib", cuda_home / "lib64")
    merge(r / "lib64", cuda_home / "lib64")
sys_cuda = pathlib.Path("/usr/local/cuda")
for hdr in ("cuda.h", "cudaProfiler.h"):
    if (sys_cuda / "include" / hdr).is_file() and not (cuda_home / "include" / hdr).exists():
        (cuda_home / "include" / hdr).symlink_to((sys_cuda / "include" / hdr).resolve())
if (sys_cuda / "lib64/stubs").is_dir() and not (cuda_home / "lib64/stubs").exists():
    (cuda_home / "lib64/stubs").symlink_to((sys_cuda / "lib64/stubs").resolve())
for sp_str in site.getsitepackages():
    tlib = pathlib.Path(sp_str) / "torch" / "lib"
    if tlib.is_dir():
        for f in tlib.glob("libcudart.so*"):
            if not (cuda_home / "lib64" / f.name).exists():
                (cuda_home / "lib64" / f.name).symlink_to(f.resolve())
for so_ver in sorted((cuda_home / "lib64").glob("lib*.so.*")):
    base_link = cuda_home / "lib64" / (so_ver.name.split(".so.")[0] + ".so")
    if not base_link.exists() and not base_link.is_symlink():
        base_link.symlink_to(so_ver.name)
if not (cuda_home / "lib64/libcudart.so").exists() and (sys_cuda / "lib64/libcudart.so").exists():
    (cuda_home / "lib64/libcudart.so").symlink_to((sys_cuda / "lib64/libcudart.so").resolve())
assert (cuda_home / "bin/nvcc").is_file(), "Install nvidia-cuda-nvcc>=12.9 or nvidia-cuda-nvcc-cu12>=12.9!"
print("[cuda_home]", subprocess.check_output([str(cuda_home / "bin/nvcc"), "--version"], text=True).strip().splitlines()[-1])
PY
  export CUDA_HOME="$W/cuda_home"
  export CUDA_PATH="$W/cuda_home"
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
fi

EXTRA_VLLM_ARGS=""
if vllm serve --help 2>&1 | grep -q -- '--language-model-only'; then
  EXTRA_VLLM_ARGS="--language-model-only"
fi

start_server() {
  local tag=$1 depth=$2 zero=$3 omega=$4 ref=$5 ckdir=$6
  stop_server
  log "Starting vLLM server [$tag]: ckpt=$ckdir depth=$depth zero=$zero omega=$omega ref=$ref tp=$NGPU extra='$EXTRA_VLLM_ARGS'"
  env \
    DSV41_LOOP_DIR="$ckdir" \
    DSV41_LOOP_DEPTH="$depth" \
    DSV41_LOOP_ZERO="$zero" \
    DSV41_LOOP_CD_OMEGA="$omega" \
    DSV41_LOOP_CD_REF="$ref" \
    vllm serve "$M" \
      --served-model-name "deepseek-v41-flash-1017" \
      --host 127.0.0.1 --port 8000 \
      --tensor-parallel-size "$NGPU" \
      --tokenizer-mode deepseek_v41 \
      --reasoning-parser deepseek_v41 \
      --kv-cache-dtype fp8_ds_mla \
      --engram-config '{"cpu_offload":true}' \
      --max-model-len 36864 \
      --max-num-seqs 14 \
      --max-num-batched-tokens 8192 \
      --gpu-memory-utilization 0.93 \
      --enforce-eager \
      --no-swa-bounded-replay \
      --trust-remote-code \
      $EXTRA_VLLM_ARGS \
      > "$R/logs/vllm_${tag}.log" 2>&1 &
  SRV_PID=$!
  for i in $(seq 1 900); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      log "vLLM server [$tag] READY in $((i*2))s"
      return 0
    fi
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 50 "$R/logs/vllm_${tag}.log"; return 1; }
    sleep 2
  done
  return 1
}

run_gate0_probes() {
  python - "$1" <<'PY'
import json, sys, urllib.request
prompts = [
    "Write a Python function `is_prime(n)` and nothing else.",
    "Solve step by step: what is 17 * 23 + 19?",
    "In one short paragraph, explain why sliding window attention saves memory.",
]
outs = []
for p in prompts:
    payload = {"model": "deepseek-v41-flash-1017", "messages": [{"role": "user", "content": p}], "max_tokens": 96, "temperature": 0.0, "seed": 42}
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    msg = d["choices"][0]["message"]
    outs.append({"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "", "tokens": (d.get("usage") or {}).get("completion_tokens")})
open(sys.argv[1], "w").write(json.dumps(outs, indent=2) + "\n")
PY
}

slice_subsets() {
  local arm_dir=$1 arm_name=$2 batch_wall_s=${3:-0}
  local gpu_desc
  gpu_desc="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1 | xargs)"
  python - "$arm_dir" "$W/bundle" "$arm_name" "$batch_wall_s" "${RUNPOD_POD_ID:-local}" "$(hostname)" "${NGPU}x ${gpu_desc} (${CG_GB}GB RAM)" <<'PY'
import json, pathlib, statistics, sys
arm_dir, bundle, arm_name = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
batch_wall_s, pod_id, host_name, hw_spec = float(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7]
rf = arm_dir / "results.jsonl"
if not rf.exists():
    sys.exit(0)
rows = [json.loads(x) for x in rf.read_text().splitlines() if x.strip() and not json.loads(x).get("error")]
by_id = {r["question_id"]: r for r in rows}
tot_tok_all = sum(r.get("completion_tokens") or 0 for r in rows)
out = {
    "_batch_metrics": {
        "host": f"RunPod:{pod_id} ({host_name})",
        "hardware": hw_spec,
        "engine": "vLLM + dsv41_loop (MXFP4/FP8/BF16)",
        "concurrency": 12,
        "n_total": len(rows),
        "batch_wall_s": round(batch_wall_s, 1),
        "batch_wall_min": round(batch_wall_s / 60.0, 2),
        "total_completion_tokens": tot_tok_all,
        "effective_batch_tok_per_s": round(tot_tok_all / max(0.1, batch_wall_s), 1) if batch_wall_s > 0 else None,
    }
}
for sub, fn in [("all33", "lcb_all33.txt"), ("smoke4", "lcb_smoke4.txt"), ("lcb_v6_20", "lcb_v6_20.txt"), ("R13", "lcb_hard_R13.txt")]:
    f = bundle / fn
    if not f.exists():
        f = bundle / fn.replace("lcb_", "").replace("all33", "all35")
    if not f.exists():
        continue
    ids = f.read_text().split()
    hit = [by_id[i] for i in ids if i in by_id]
    n = len(hit)
    if n == 0:
        continue
    p = sum(bool(r["passed"]) for r in hit)
    pl = sum(bool(r.get("passed_lenient", r["passed"])) for r in hit)
    c = sum(bool(r["cap_hit"]) for r in hit)
    toks = [r.get("completion_tokens") or 0 for r in hit]
    pass_toks = [r.get("completion_tokens") or 0 for r in hit if r["passed"]]
    walls = [float(r.get("wall_s") or 0.0) for r in hit]
    sum_tok, sum_wall = sum(toks), sum(walls)
    out[sub] = {
        "n": n, "expected": len(ids), "pass": p, "pass_lenient": pl, "pass_at_1": round(p / n, 4),
        "cap_hits": c, "total_tokens": sum_tok, "mean_tokens": round(sum_tok / n, 1),
        "median_tokens": round(statistics.median(toks), 1),
        "mean_tokens_passed": round(sum(pass_toks) / len(pass_toks), 1) if pass_toks else None,
        "sum_req_wall_s": round(sum_wall, 1), "mean_req_wall_s": round(sum_wall / n, 1),
        "median_req_wall_s": round(statistics.median(walls), 1), "max_req_wall_s": round(max(walls), 1),
        "single_seq_tok_per_s": round(sum_tok / max(0.1, sum_wall), 1),
    }
(arm_dir / "subsets_summary.json").write_text(json.dumps(out, indent=2) + "\n")
PY
}

CK_LABEL=$(basename "$CK")
ALL_IDS="$W/bundle/lcb_all33.txt"
[ -f "$ALL_IDS" ] || ALL_IDS="$W/bundle/all35.txt"

start_server "gate0_T1" 1 0 0.0 prev "$CK"
run_gate0_probes "$R/gate0_T1.json"
start_server "gate0_T2_zero" 2 1 0.0 prev "$CK"
run_gate0_probes "$R/gate0_T2_zero.json"
python - "$R/gate0_T1.json" "$R/gate0_T2_zero.json" <<'PY'
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
assert a == b, f"Gate 0 failed: {sys.argv[1]} != {sys.argv[2]}"
print("GATE 0 PASSED: 3/3 exact match")
PY

run_arm() {
  local arm_tag=$1 depth=$2 omega=$3 ref=$4 ckdir=$5 min_left=$6
  local left_m=$(( CAP_MIN - ($(date +%s) - T_START) / 60 ))
  [ "$left_m" -ge "$min_left" ] || { log "Skipping $arm_tag (${left_m}m < ${min_left}m)"; return 0; }
  start_server "$arm_tag" "$depth" 0 "$omega" "$ref" "$ckdir"
  local t0=$(date +%s)
  python "$W/bundle/lcb_eval.py" --server http://127.0.0.1:8000 --problems "$PROBLEMS" \
    --ids "$ALL_IDS" --arm "$arm_tag" --effort high --max-tokens 32768 --concurrency 12 --retries 2 \
    --out "$R/$arm_tag"
  slice_subsets "$R/$arm_tag" "$arm_tag" "$(( $(date +%s) - t0 ))"
}

run_arm "${CK_LABEL}_loop2"    2 0.0 prev "$CK" 20
run_arm "${CK_LABEL}_loop2_cd" 2 0.3 prev "$CK" 22
run_arm "${CK_LABEL}_loop3"    3 0.0 prev "$CK" 24
run_arm "${CK_LABEL}_loop3_cd" 3 0.3 prev "$CK" 24
if [ -f "$W/ckpt_r5a/loop.json" ]; then
  run_arm "r5a_loop2"    2 0.0 prev "$W/ckpt_r5a" 22
  run_arm "r5a_loop2_cd" 2 0.3 prev "$W/ckpt_r5a" 22
  run_arm "r5a_loop3"    3 0.0 prev "$W/ckpt_r5a" 24
  run_arm "r5a_loop3_cd" 3 0.3 prev "$W/ckpt_r5a" 24
fi
stop_server
