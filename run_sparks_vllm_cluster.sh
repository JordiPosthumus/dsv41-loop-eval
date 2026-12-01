#!/usr/bin/env bash
# Turnkey Full-Precision Multi-Node Launcher for Merged NVIDIA DGX Sparks (4x or 8x 128GB GB10)
#
# Supports two ways DGX Sparks may be configured:
#   Case 1 — Sparks are ALREADY joined into a Ray cluster (e.g. NVIDIA's stacked-Sparks playbook):
#     ./run_sparks_vllm_cluster.sh 2-3
#     ./run_sparks_vllm_cluster.sh 4-6
#
#   Case 2 — Raw SSH-reachable Sparks (`spark1,spark2,spark3,spark4` over 200GbE QSFP / LAN):
#     ./run_sparks_vllm_cluster.sh --sparks 192.168.100.1,192.168.100.2,192.168.100.3,192.168.100.4 -- 2-3
#     ./run_sparks_vllm_cluster.sh --sparks 192.168.100.1,192.168.100.2,192.168.100.3,192.168.100.4 -- 4-6
#
# Why >= 4 DGX Sparks are required for Full-Precision:
#   DeepSeek-V4.1-Flash-1017 Full-Precision (MXFP4/FP8 + 94GB CPU-offloaded Engram) requires ~315 GB
#   of weights + ~95 GB host Engram + KV cache across ranks -> 4x 128GB DGX Sparks (512 GB total) fits cleanly!
set -uo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPARKS_CSV=""
IFACE="auto"
SHARED_FS="0"
MODEL_DIR="${HF_MODEL_DIR:-$HOME/.cache/dsv41_fullres/DeepSeek-V4.1-Flash-1017}"

EVAL_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --sparks)     SPARKS_CSV="$2"; shift 2 ;;
    --iface)      IFACE="$2"; shift 2 ;;
    --model-dir)  MODEL_DIR="$2"; shift 2 ;;
    --shared-fs)  SHARED_FS="1"; shift ;;
    --)           shift; EVAL_ARGS+=("$@"); break ;;
    *)            EVAL_ARGS+=("$1"); shift ;;
  esac
done
[ "${#EVAL_ARGS[@]}" -gt 0 ] || EVAL_ARGS=("2-3")

log() { echo "$(date '+%F %T') [sparks-vllm] $*"; }

VLLM_LOOP_SRC="$KIT_DIR/vllm_loop"
[ -d "$VLLM_LOOP_SRC" ] || VLLM_LOOP_SRC="$(cd "$KIT_DIR/../../vllm_loop" 2>/dev/null && pwd || true)"
[ -d "$VLLM_LOOP_SRC" ] || { echo "FATAL: vllm_loop plugin directory not found!" >&2; exit 2; }

VENV="$KIT_DIR/.venv"

# Helper that installs vLLM nightly + Ray + CUDA >=12.9 nvcc + dsv41_loop plugin on a single node
read -r -d '' NODE_SETUP_SH <<'EOS' || true
set -euo pipefail
KIT_DIR="$1"
VLLM_LOOP_SRC="$2"
VENV="$KIT_DIR/.venv"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
  export PATH="$HOME/.local/bin:$PATH"
fi
[ -x "$VENV/bin/python" ] || uv venv -q -p 3.12 "$VENV"
. "$VENV/bin/activate"
if ! python -c "import vllm, ray" >/dev/null 2>&1; then
  uv pip install -q --prerelease=allow \
    "vllm" "ray[default]" "huggingface_hub[hf_xet]" pytest safetensors \
    --extra-index-url https://wheels.vllm.ai/nightly
  uv pip install -q --prerelease=allow "flashinfer-cubin" --extra-index-url https://wheels.vllm.ai/nightly 2>/dev/null || true
fi
uv pip install -q --no-deps -e "$VLLM_LOOP_SRC"
EOS

detect_fast_iface() {
  if [ "$IFACE" != "auto" ]; then echo "$IFACE"; return 0; fi
  # Prefer ConnectX-7 200GbE QSFP interface on DGX Spark if link is up, else default route interface
  python3 - <<'PY'
import glob, os, subprocess
best = ("", -1)
for p in glob.glob("/sys/class/net/*/speed"):
    nic = p.split("/")[4]
    if nic == "lo" or nic.startswith(("docker", "veth", "br-", "virbr")):
        continue
    try:
        st = open(f"/sys/class/net/{nic}/operstate").read().strip()
        sp = int(open(p).read().strip())
        if st == "up" and sp > best[1]:
            best = (nic, sp)
    except Exception:
        pass
if best[0]:
    print(best[0])
else:
    out = subprocess.check_output(["ip", "route", "get", "1.1.1.1"], text=True)
    parts = out.split()
    print(parts[parts.index("dev") + 1] if "dev" in parts else "eth0")
PY
}

FAST_NIC="$(detect_fast_iface)"
export NCCL_SOCKET_IFNAME="$FAST_NIC"
export GLOO_SOCKET_IFNAME="$FAST_NIC"
export TP_SOCKET_IFNAME="$FAST_NIC"
log "Selected high-speed interconnect interface: $FAST_NIC"

if [ -n "$SPARKS_CSV" ]; then
  IFS=',' read -r -a NODES <<< "$SPARKS_CSV"
  [ "${#NODES[@]}" -ge 4 ] || {
    echo "FATAL: Full-Precision DeepSeek-V4.1 (476 GB) needs >= 4 merged DGX Sparks (got ${#NODES[@]})." >&2
    echo "       For 1-3 standalone Sparks, run 1.75-bpw instead or pass 4 Spark IPs to --sparks!" >&2
    exit 2
  }
  HEAD_IP="${NODES[0]}"
  log "Bootstrapping ${#NODES[@]}-Spark cluster (head=$HEAD_IP, workers=${NODES[*]:1})..."
  bash -c "$NODE_SETUP_SH" _ "$KIT_DIR" "$VLLM_LOOP_SRC"

  for w in "${NODES[@]:1}"; do
    log "Syncing kit + installing vLLM & dsv41_loop plugin on Spark worker $w..."
    if [ "$SHARED_FS" != "1" ]; then
      ssh -o BatchMode=yes "$w" "mkdir -p '$KIT_DIR'"
      rsync -rlDz --exclude 'results' --exclude '.venv' "$KIT_DIR/" "$w:$KIT_DIR/"
      if [ "$VLLM_LOOP_SRC" != "$KIT_DIR/vllm_loop" ]; then
        ssh -o BatchMode=yes "$w" "mkdir -p '$VLLM_LOOP_SRC'"
        rsync -rlDz "$VLLM_LOOP_SRC/" "$w:$VLLM_LOOP_SRC/"
      fi
    fi
    ssh -o BatchMode=yes "$w" "bash -s -- '$KIT_DIR' '$VLLM_LOOP_SRC'" <<< "$NODE_SETUP_SH"
  done

  log "Downloading Full-Precision model ($MODEL_DIR) across Spark nodes..."
  dl_py="from huggingface_hub import snapshot_download; snapshot_download('deepseek-ai/DeepSeek-V4.1-Flash-1017', local_dir='$MODEL_DIR', max_workers=8)"
  "$VENV/bin/python" -c "$dl_py" &
  pids=($!)
  if [ "$SHARED_FS" != "1" ]; then
    for w in "${NODES[@]:1}"; do
      ssh -o BatchMode=yes "$w" "'$VENV/bin/python' -c \"$dl_py\"" &
      pids+=($!)
    done
  fi
  for p in "${pids[@]}"; do wait "$p"; done

  log "Starting Ray head on $HEAD_IP:6379 and joining ${#NODES[@]} Sparks..."
  "$VENV/bin/ray" stop --force >/dev/null 2>&1 || true
  NCCL_SOCKET_IFNAME="$FAST_NIC" GLOO_SOCKET_IFNAME="$FAST_NIC" \
    "$VENV/bin/ray" start --head --node-ip-address="$HEAD_IP" --port=6379 --num-gpus=1
  for w in "${NODES[@]:1}"; do
    ssh -o BatchMode=yes "$w" \
      "export NCCL_SOCKET_IFNAME='$FAST_NIC' GLOO_SOCKET_IFNAME='$FAST_NIC' PATH='$KIT_DIR/.venv/bin':\$PATH; '$VENV/bin/ray' stop --force >/dev/null 2>&1 || true; '$VENV/bin/ray' start --address='$HEAD_IP:6379' --num-gpus=1"
  done
  sleep 5
  "$VENV/bin/ray" status
else
  log "Setting up local node environment (assuming multi-Spark Ray cluster is already up or local multi-GPU host)..."
  bash -c "$NODE_SETUP_SH" _ "$KIT_DIR" "$VLLM_LOOP_SRC"
fi

export PATH="$VENV/bin:$PATH"
export VLLM_BIN="$VENV/bin/vllm"
export HF_MODEL_DIR="$MODEL_DIR"

log "Launching Full-Precision Loop x LoopCD grid via run_friend_eval: ${EVAL_ARGS[*]}"
exec "$KIT_DIR/run_friend_eval" "${EVAL_ARGS[@]}" --backend vllm
