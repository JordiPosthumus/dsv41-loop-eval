# DeepSeek-V4.1 Looped Reasoning (`R5-A`) — 1-Command Eval Kit

Self-contained evaluation kit for **Apple Silicon M3 Ultra (`512 GB`)** (`1.75-bpw` STQ via `sushi`) and **Merged NVIDIA DGX Sparks (`4× 128 GB` GB10)** (Full-Precision `MXFP4/FP8` via `vLLM` + `dsv41_loop`).

Zero API keys or private accounts required — base models download automatically from public Hugging Face repos on first run.

---

## Quickstart A — Mac Studio **`M3 Ultra 512 GB`** (`1.75-bpw` STQ, 100% RAM-Pinned)

Unpack and run **one command**:

```bash
tar xzf dsv41-loop-friend-eval-kit.tar.gz
cd dsv41-loop-friend-eval-kit

# 1) Optional 5-minute sanity check (4 fast baseline-failing problems):
./run_friend_eval 2 --cd off --suite fast4

# 2) Run Loops 2 & 3 (with AND without LoopCD omega=0.3) across all 33 LCBv6 problems:
./run_friend_eval 2-3

# 3) Run Loops 4, 5 & 6 (with AND without LoopCD omega=0.3):
./run_friend_eval 4-6
```

- **512 GB RAM Auto-Tuning:** `run_friend_eval` automatically detects `512 GB` unified memory, pins **100% of the `125 GB` model in RAM** (zero SSD streaming), and runs **2 grid cells in parallel** (`--workers 2`, override with `--workers 1` or `--workers 3`).
- **Resumable:** Safe to `Ctrl-C` and re-run anytime — completed problems are never re-generated.

---

## Quickstart B — **Merged NVIDIA DGX Sparks (`4× 128 GB` GB10 = `512 GB`)** (Full-Precision `MXFP4/FP8`)

Full-Precision `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`476 GB` on disk; `~79 GiB/rank` GPU weights + CPU-offloaded Engram) fits cleanly across **`4` merged `128 GB` DGX Sparks** over `200 GbE` QSFP:

### Case 1: Sparks are *already* joined in a Ray cluster (`ray status` shows 4 GPUs)
```bash
tar xzf dsv41-loop-friend-eval-kit.tar.gz
cd dsv41-loop-friend-eval-kit

# Loops 2 & 3 (w/o and w/ LoopCD):
./run_sparks_vllm_cluster.sh 2-3

# Loops 4, 5 & 6 (w/o and w/ LoopCD):
./run_sparks_vllm_cluster.sh 4-6
```

### Case 2: Raw SSH-reachable Sparks (script auto-sets up venv + plugin + Ray over 200GbE NIC)
```bash
./run_sparks_vllm_cluster.sh --sparks 192.168.100.1,192.168.100.2,192.168.100.3,192.168.100.4 -- 2-3
./run_sparks_vllm_cluster.sh --sparks 192.168.100.1,192.168.100.2,192.168.100.3,192.168.100.4 -- 4-6
```
*(Add `--shared-fs` if all 4 Sparks mount the same shared home/NFS directory so the model downloads only once.)*

---

## Splitting Across Multiple Separate Machines (`--shard k/N`)

If you have multiple independent Macs or multiple `4×` Spark pods, split the `33` problems cleanly with `--shard`:

```bash
# Machine 1:
./run_friend_eval 2-3 --shard 1/2

# Machine 2:
./run_friend_eval 2-3 --shard 2/2
```

---

## Output Files to Send Back

After each arm completes, a live Markdown scoreboard (with built-in Stock `1.75-bpw` and Stock Full-Precision baselines) is printed to the terminal and saved to:
- `results/FRIEND_EVAL_SUMMARY.md`
- `results/FRIEND_EVAL_SUMMARY.json`
- `results/*/results.jsonl` (per-problem completions & unit-test grades)
