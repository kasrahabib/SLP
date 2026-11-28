#!/usr/bin/env bash
# The full run on two RTX 4090s. GPU 0 runs outer folds 1-5 of every model, GPU 1 folds 6-10.
# Each GPU has two equal workers, started in separate tmux windows:
#
#   scripts/run_all.sh 0 a     # GPU 0, every model in turn
#   scripts/run_all.sh 0 b     # the same, taking whatever the other worker has not locked
#   scripts/run_all.sh 1 a     # the same for GPU 1
#   scripts/run_all.sh 1 b
#   scripts/run_all.sh cpu     # SVM and logistic regression
#   scripts/run_all.sh flat 0  # the final 3-fold search, one worker per card: flat 0 and flat 1
#   scripts/run_all.sh calibration   # one DeBERTa fold on GPU 0, before the full run
#
# Worst-case memory per job on a 24 GB card, with gradient checkpointing on both LLMs: Qwen 10 GB,
# Llama 8 GB, DeBERTa 7 GB, BERT 4 GB. Any pair fits on one card, so the workers need no order
# between models and both walk the same model list.
#
# A job takes a lock (.running) before it starts and writes DONE last. Workers skip jobs that are
# done or locked, so a stopped worker is restarted with the same command. After a crash that
# killed a worker, remove the stale .running directory of its job.
set -u

GPU="${1:?usage: scripts/run_all.sh <0|1> <a|b>, or flat <0|1>, or cpu, or calibration}"
WORKER="${2:-}"
cd "$(dirname "$0")/.."
JOBS=$(python -c "from nested_cv_common import JOB_ROOT; print(JOB_ROOT)" 2>/dev/null)
ARTIFACTS=$(python -c "from nested_cv_common import ARTIFACT_ROOT; print(ARTIFACT_ROOT)" 2>/dev/null)
LOG="logs/queue_${GPU}${WORKER}.log"
mkdir -p logs "$ARTIFACTS/timing"

# One timestamp per worker. The elapsed time of a run is the earliest start to the latest end, so
# time in which a card ran empty because nothing was left to do counts as well.
STAMP="$ARTIFACTS/timing/$([ "$GPU" = flat ] && echo flat || echo nested)_${GPU}${WORKER}"
date +%s > "$STAMP.start"
trap 'date +%s > "$STAMP.end"' EXIT

case "$GPU" in
  0) FOLDS="1 2 3 4 5" ;;
  1) FOLDS="6 7 8 9 10" ;;
  *) FOLDS="1 2 3 4 5 6 7 8 9 10" ;;
esac

run () {  # run <model> <gpu>: every outer fold of FOLDS that is neither done nor taken
  local model="$1" gpu="$2"
  for fold in $FOLDS; do
    local out="$JOBS/$model/fold$(printf %02d "$fold")"
    [ -f "$out/DONE" ] && continue
    mkdir -p "$out"
    mkdir "$out/.running" 2>/dev/null || continue
    [ -f "$out/DONE" ] && { rmdir "$out/.running"; continue; }
    echo "[$(date '+%F %T')] start $model fold $fold on $gpu" | tee -a "$LOG"
    if papermill -k python3 --cwd models "models/$model.ipynb" "$out/$model.ipynb" -p outer_fold "$fold" -p gpu "$gpu" \
        >> "logs/${model}_${GPU}${WORKER}.log" 2>&1; then
      echo "[$(date '+%F %T')] done  $model fold $fold" | tee -a "$LOG"
    else
      echo "[$(date '+%F %T')] FAILED $model fold $fold, see $out/$model.ipynb" | tee -a "$LOG"
    fi
    rmdir "$out/.running"
  done
}

undone () {  # undone <model>...: how many folds of FOLDS of these models are not done
  local count=0
  for model in "$@"; do
    for fold in $FOLDS; do
      [ -f "$JOBS/$model/fold$(printf %02d "$fold")/DONE" ] || count=$((count + 1))
    done
  done
  echo "$count"
}

retry () {  # retry <model> <gpu>: up to three passes, since a job can fail when a card is full
  for pass in 1 2 3; do
    [ "$(undone "$1")" -eq 0 ] && return
    [ "$pass" -gt 1 ] && echo "[$(date '+%F %T')] pass $pass over $1" | tee -a "$LOG"
    run "$1" "$2"
    sleep 60
  done
  [ "$(undone "$1")" -gt 0 ] && echo "[$(date '+%F %T')] $1 still has $(undone "$1") folds left" | tee -a "$LOG"
}

case "$GPU$WORKER" in
  0a|0b|1a|1b)
    # The expensive models first, so the cheap ones fill the tail of the queue.
    for model in qwen3_4b llama32_3b deberta_v3_base bert_base_cased; do
      retry "$model" "$GPU"
    done
    ;;
  cpu)
    retry svm cpu
    retry logistic_regression cpu
    ;;
  flat*)
    # One worker per card. Each takes the next model whose final search is not done yet.
    for model in qwen3_4b llama32_3b deberta_v3_base bert_base_cased svm logistic_regression; do
      out="$ARTIFACTS/flat_search/$model"
      [ -f "$out/DONE" ] && continue
      mkdir -p "$out"
      mkdir "$out/.running" 2>/dev/null || continue
      device="$WORKER"
      case "$model" in svm|logistic_regression) device=cpu ;; esac
      echo "[$(date '+%F %T')] start flat search $model on $device" | tee -a "$LOG"
      if papermill -k python3 --cwd notebooks notebooks/05_final_search.ipynb "$out/05_final_search.ipynb" \
          -p model "$model" -p gpu "$device" >> "logs/flat_${model}.log" 2>&1; then
        echo "[$(date '+%F %T')] done  flat search $model" | tee -a "$LOG"
      else
        echo "[$(date '+%F %T')] FAILED flat search $model, see $out/05_final_search.ipynb" | tee -a "$LOG"
      fi
      rmdir "$out/.running"
    done
    ;;
  calibration)
    FOLDS="1"
    time run deberta_v3_base 0
    ;;
  *)
    echo "unknown target: $GPU $WORKER"; exit 1 ;;
esac

echo "[$(date '+%F %T')] worker $GPU$WORKER finished" | tee -a "$LOG"
