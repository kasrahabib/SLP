#!/usr/bin/env bash
# Checks on the GPU box before the full run. Uses one GPU:  scripts/preflight.sh 1
# Training is capped at one epoch and everything goes to artifacts_nested_preflight,
# which is deleted afterwards. Takes about an hour.
set -eu

GPU="${1:-0}"
cd "$(dirname "$0")/.."
export RQ4_SUFFIX="_preflight" RQ4_SMOKE_MAX_EPOCHS=1
OUT=$(python -c "from nested_cv_common import ARTIFACT_ROOT; print(ARTIFACT_ROOT)" 2>/dev/null)
JOBS="$OUT/jobs"
mkdir -p "$OUT/logs"

nb () {  # nb <notebook> <output name> [papermill parameters]
  local notebook="$1" name="$2"; shift 2
  echo "[$(date +%T)] $name"
  papermill -k python3 --cwd "$(dirname "$notebook")" "$notebook" "$OUT/$name.ipynb" "$@" > "$OUT/logs/$name.log" 2>&1 \
    || { echo "  FAILED, see $OUT/logs/$name.log"; exit 1; }
}

finished_trials () {  # finished_trials <model> <fold>
  python - "$1" "$2" <<'PY' 2>/dev/null || echo 0
import sys
import optuna
from optuna.trial import TrialState
from nested_cv_common import job_dir
model_name, fold = sys.argv[1], int(sys.argv[2])
study = optuna.load_study(study_name=f"{model_name}_fold{fold:02d}", storage=f"sqlite:///{job_dir(model_name, fold) / 'study.db'}")
print(len(study.get_trials(states=[TrialState.COMPLETE, TrialState.PRUNED])))
PY
}

echo "1. Folds and checks"
nb notebooks/01_make_folds.ipynb 01_make_folds

echo "2. Classical models, two outer folds each"
for model in svm logistic_regression; do
  for fold in 1 2; do
    nb models/$model.ipynb ${model}_fold$fold -p outer_fold $fold -p gpu cpu -p n_trials 12
  done
done

echo "3. Encoders and LLMs, one outer fold each"
for model in bert_base_cased deberta_v3_base llama32_3b qwen3_4b; do
  nb models/$model.ipynb ${model}_fold1 -p outer_fold 1 -p gpu "$GPU" -p n_trials 3
done

echo "4. Resume: stop a job after two finished trials, then run it again"
setsid papermill -k python3 --cwd models models/bert_base_cased.ipynb "$OUT/resume_first.ipynb" \
  -p outer_fold 2 -p gpu "$GPU" -p n_trials 8 > "$OUT/logs/resume_first.log" 2>&1 &
pid=$!
until [ "$(finished_trials bert_base_cased 2)" -ge 2 ]; do
  kill -0 "$pid" 2>/dev/null || { echo "  the first run ended early, see $OUT/logs/resume_first.log"; exit 1; }
  sleep 2
done
kill -- -"$pid"; wait "$pid" || true
sleep 5
echo "  stopped after $(finished_trials bert_base_cased 2) finished trials"
nb models/bert_base_cased.ipynb resume_second -p outer_fold 2 -p gpu "$GPU" -p n_trials 8
python - "$JOBS/bert_base_cased/fold02" <<'PY'
import sys
import pandas as pd
runs = pd.read_csv(f"{sys.argv[1]}/runs.csv")
history = pd.read_csv(f"{sys.argv[1]}/search_history.csv")
ok = runs.optuna_trials[0] == 8 and len(history) == 8 and bool(runs.resumed[0])
print(f"  trials {runs.optuna_trials[0]}, history rows {len(history)}, resumed {runs.resumed[0]}:", "OK" if ok else "FAILED")
PY

echo "5. Attention: eager against sdpa, same configuration, outer fold 1, inner fold 1"
for model in llama32_3b qwen3_4b; do
  for attention in eager sdpa; do
    RQ4_ATTN_IMPL=$attention RQ4_ALLOW_CUDNN_SDP=$([ $attention = sdpa ] && echo 1 || echo 0) \
    CUDA_VISIBLE_DEVICES="$GPU" python - "$model" "$attention" <<'PY' 2>> "$OUT/logs/attention.log"
import sys
from nested_cv_common import ARTIFACT_ROOT, encode_dataset, f1_scores, load_dataset, load_folds, MODELS, neural_fit_predict
model_name, attention = sys.argv[1], sys.argv[2]
params = {"learning_rate": 10 ** -3.8, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": "attn",
          "num_epochs": 1, "batch_size": 16, "class_weighting": "none"}
inner = load_folds()[1]["inner"][0]
tokenizer, encoded = encode_dataset(load_dataset(), MODELS[model_name]["checkpoint"])
y_true, y_pred, info = neural_fit_predict(model_name, params, tokenizer, encoded, inner["train_idx"], inner["valid_idx"],
                                          ARTIFACT_ROOT / "tmp")
print(f"  {model_name} {attention}: fit {info['fit_seconds']:.0f} s, macro-F1 {f1_scores(y_true, y_pred)[0]:.3f}")
PY
  done
done

echo "6. Results notebook"
nb notebooks/03_results.ipynb 03_results

echo
echo "Warnings in the job notebooks:"
grep -l "predicts a single class" "$JOBS"/*/fold*/*.ipynb "$OUT"/*.ipynb 2>/dev/null || echo "  none"
echo "Preflight complete. Delete $OUT before the full run."
