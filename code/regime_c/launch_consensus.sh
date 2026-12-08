#!/usr/bin/env bash
#
# launch_consensus.sh — queue the consensus runs on a shared GPU box.
#
#   MODE=reddit  ./launch_consensus.sh   # lambda sweep + twopart on Reddit stratified
#   LAM=0.5 MODE=bluesky ./launch_consensus.sh   # chosen lambda + twopart on Bluesky
#   MODE=all LAM=0.5 ./launch_consensus.sh
#   BUILD_TARGETS=1 MODE=reddit ./launch_consensus.sh   # also (re)build soft targets
#
# Requires the tokenised caches from run_scripts_5labellers/pretokenize.py.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
RUN_ROOT="${RUN_ROOT:-/data/nfs/larry/runs_time/56_dims_reditts}"
CACHE_ROOT="${CACHE_ROOT:-$RUN_ROOT/tokenized_cache}"
MEM_FREE_MIB="${MEM_FREE_MIB:-2000}"
MODE="${MODE:-reddit}"
LAM="${LAM:-0.0}"
BUILD_TARGETS="${BUILD_TARGETS:-0}"
export RUN_ROOT CACHE_ROOT
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

BLUESKY_PARQUET="${BLUESKY_PARQUET:-}"; BLUESKY_SPLITS="${BLUESKY_SPLITS:-}"
REDDIT_PARQUET="${REDDIT_PARQUET:-}";  REDDIT_SPLITS="${REDDIT_SPLITS:-reddit_splits.parquet}"
LOG_DIR="$RUN_ROOT/logs"; mkdir -p "$LOG_DIR"

free_gpu() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', ' -v m="$MEM_FREE_MIB" '$2 < m {print $1; exit}'
}
declare -A BUSY=()
reap() { for g in "${!BUSY[@]}"; do kill -0 "${BUSY[$g]}" 2>/dev/null || unset 'BUSY[$g]'; done; }

launch() {  # platform split head lam
  local plat="$1" split="$2" head="$3" lam="$4" g pid log
  while :; do reap; g="$(free_gpu)"; [[ -n "$g" && -z "${BUSY[$g]:-}" ]] && break; sleep 20; done
  log="$LOG_DIR/consensus_${plat}_${split}_${head}_lam${lam}.log"
  echo "[$(date +%H:%M:%S)] GPU $g -> $plat/$split/$head/lam=$lam  (log $log)"
  CUDA_VISIBLE_DEVICES="$g" nohup "$PYTHON" "$REPO_DIR/train_consensus.py" \
      --platform "$plat" --split "$split" --head "$head" --lam "$lam" \
      --cache_dir "$CACHE_ROOT/${plat}_${split}" \
      > "$log" 2>&1 &
  BUSY[$g]=$!
}

if [[ "$BUILD_TARGETS" == "1" ]]; then
  [[ "$MODE" == "reddit" || "$MODE" == "all" ]] && \
    "$PYTHON" "$REPO_DIR/build_consensus_targets.py" --platform reddit --split stratified \
        --parquet "$REDDIT_PARQUET" --splits "$REDDIT_SPLITS"
  [[ "$MODE" == "bluesky" || "$MODE" == "all" ]] && \
    "$PYTHON" "$REPO_DIR/build_consensus_targets.py" --platform bluesky --split author \
        --parquet "$BLUESKY_PARQUET" --splits "$BLUESKY_SPLITS"
fi

if [[ "$MODE" == "reddit" || "$MODE" == "all" ]]; then
  launch reddit stratified soft    0.0
  launch reddit stratified soft    0.5
  launch reddit stratified soft    1.0
  launch reddit stratified twopart 0.0
fi
if [[ "$MODE" == "bluesky" || "$MODE" == "all" ]]; then
  launch bluesky author soft    "$LAM"
  launch bluesky author twopart 0.0
fi

echo "launched; waiting..."; wait; echo "done at $(date +%H:%M:%S)"
