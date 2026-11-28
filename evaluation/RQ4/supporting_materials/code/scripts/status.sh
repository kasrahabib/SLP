#!/usr/bin/env bash
# Progress of the run, e.g. from a laptop: ssh <box> ~/eval/rq4_nested/scripts/status.sh
cd "$(dirname "$0")/.."
[ -f ../.venv/bin/activate ] && source ../.venv/bin/activate

python - <<'PY'
import optuna
from optuna.trial import TrialState
from nested_cv_common import JOB_ROOT, MODELS, N_OUTER, N_TRIALS

optuna.logging.set_verbosity(optuna.logging.ERROR)
print("Completed outer folds")
for model_name, spec in MODELS.items():
    done = sum((JOB_ROOT / model_name / f"fold{fold:02d}" / "DONE").exists() for fold in range(1, N_OUTER + 1))
    print(f"  {model_name:22s} {done:2d}/{N_OUTER}")
    for fold in range(1, N_OUTER + 1):
        job = JOB_ROOT / model_name / f"fold{fold:02d}"
        if (job / "study.db").exists() and not (job / "DONE").exists():
            study = optuna.load_study(study_name=f"{model_name}_fold{fold:02d}", storage=f"sqlite:///{job / 'study.db'}")
            finished = len(study.get_trials(states=[TrialState.COMPLETE, TrialState.PRUNED]))
            running = "running" if (job / ".running").exists() else "not running"
            print(f"    fold {fold}: {finished}/{N_TRIALS[spec['family']]} trials finished, {running}")
PY

echo
echo "Latest queue entries"
tail -q -n 1 logs/queue_*.log 2>/dev/null
echo
echo "Failures"
grep -h FAILED logs/queue_*.log 2>/dev/null || echo "  none"
echo
df -h "$(pwd)" | tail -1 | awk '{print "Disk: " $4 " free of " $2 " (" $5 " used)"}'
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
