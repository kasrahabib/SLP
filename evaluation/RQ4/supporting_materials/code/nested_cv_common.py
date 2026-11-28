import gc
import hashlib
import json
import os
import time
from pathlib import Path

import datasets
import numpy as np
import optuna
import pandas as pd
import torch
import transformers
from optuna.trial import TrialState
from sklearn.metrics import precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
N_OUTER = 10
N_INNER = 3
N_STARTUP_TRIALS = 10
N_TRIALS = {"classical": 150, "plm": 40, "llm": 40}

MAX_LEN = 128
EVAL_BATCH_SIZE = 64

# Fallbacks for spaces that do not contain them, the classical models only.
WARMUP_RATIO = 0.06
WEIGHT_DECAY = 0.01
LR_SCHEDULER = "cosine"
TEXT_COLUMN = "Requirement Sentences"

# The study seed uses model_number, so the numbers are fixed here.
MODELS = {
    "svm": {"number": 0, "family": "classical", "estimator": "linear_svc"},
    "logistic_regression": {"number": 1, "family": "classical", "estimator": "logreg"},
    "bert_base_cased": {"number": 2, "family": "plm", "hub_id": "bert-base-cased",
                        "checkpoint": os.environ.get("RQ4_BERT_CKPT", "bert-base-cased")},
    "deberta_v3_base": {"number": 3, "family": "plm", "hub_id": "microsoft/deberta-v3-base",
                        "checkpoint": os.environ.get("RQ4_DEBERTA_CKPT", "microsoft/deberta-v3-base")},
    "qwen3_4b": {"number": 4, "family": "llm", "hub_id": "Qwen/Qwen3-4B", "gradient_checkpointing": True,
                 "checkpoint": os.environ.get("RQ4_QWEN_CKPT", "Qwen/Qwen3-4B")},
    "llama32_3b": {"number": 5, "family": "llm", "hub_id": "meta-llama/Llama-3.2-3B-Instruct",
                   "gradient_checkpointing": True,
                   "checkpoint": os.environ.get("RQ4_LLAMA_CKPT", "meta-llama/Llama-3.2-3B-Instruct")},
}

LORA_TARGETS = {
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "attn_mlp": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}

# Only set by preflight.sh. The real run leaves both at their defaults.
SMOKE_MAX_EPOCHS = int(os.environ.get("RQ4_SMOKE_MAX_EPOCHS", 0))
ATTN_IMPLEMENTATION = os.environ.get("RQ4_ATTN_IMPL", "eager")

# cuDNN attention failed on the COMA driver; RQ4_ALLOW_CUDNN_SDP=1 turns it back on.
if os.environ.get("RQ4_ALLOW_CUDNN_SDP", "0") != "1":
    torch.backends.cuda.enable_cudnn_sdp(False)

optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_LOCATIONS = [
    "nfsubs_sward_single_fold",
    "datasets/multiclass_training_data/nfsubs_sward_single_fold",
    "rq4_replication/datasets_with_SwaRD/multiclass_training_data/nfsubs_sward_single_fold",
]


def find_project_root():
    if os.environ.get("RQ4_ROOT"):
        return Path(os.environ["RQ4_ROOT"]).resolve()
    start = Path(__file__).resolve().parent
    for candidate in [start, *start.parents][:4]:
        for relative in DATA_LOCATIONS:
            if (candidate / relative).exists():
                return candidate
    raise FileNotFoundError("nfsubs_sward_single_fold not found, set RQ4_ROOT")


PROJECT_ROOT = find_project_root()
DATA_ROOT = next(PROJECT_ROOT / r for r in DATA_LOCATIONS if (PROJECT_ROOT / r).exists())
ARTIFACT_ROOT = PROJECT_ROOT / f"artifacts_nested{os.environ.get('RQ4_SUFFIX', '')}"
SPLIT_ROOT = ARTIFACT_ROOT / "split_definitions"
JOB_ROOT = ARTIFACT_ROOT / "jobs"
FINAL_ROOT = ARTIFACT_ROOT / "final_models"


def load_dataset():
    loaded = datasets.load_from_disk(str(DATA_ROOT))
    if isinstance(loaded, datasets.DatasetDict):
        ordered = [s for s in ["train", "test"] if s in loaded]
        ordered += [s for s in sorted(loaded.keys()) if s not in ordered]
        loaded = datasets.concatenate_datasets([loaded[s] for s in ordered])
    return loaded


def normalise(text):
    return " ".join(text.split()).lower()


def load_folds():
    with open(SPLIT_ROOT / "folds.json") as handle:
        return {int(fold): split for fold, split in json.load(handle)["folds"].items()}


def job_dir(model_name, outer_fold):
    return JOB_ROOT / model_name / f"fold{outer_fold:02d}"


def f1_scores(y_true, y_pred):
    return [precision_recall_fscore_support(y_true, y_pred, average=average, zero_division=0)[2]
            for average in ["macro", "weighted", "micro"]]


def all_metrics(y_true, y_pred):
    """Precision, recall and F1 in macro, weighted and micro, as the appendix tables need them."""
    scores = {}
    for average in ["macro", "weighted", "micro"]:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average=average, zero_division=0)
        scores[f"{average}_precision"] = precision
        scores[f"{average}_recall"] = recall
        scores[f"{average}_f1"] = f1
    return scores


def class_weights(y_train, n_classes, mode):
    # Computed from the training partition of this fit only. Absent classes get weight 1.
    if mode != "balanced":
        return None
    present = np.unique(y_train)
    weights = np.ones(n_classes, dtype=np.float32)
    weights[present] = compute_class_weight("balanced", classes=present, y=y_train)
    return weights


def directory_bytes(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file() and "checkpoints" not in f.parts)


def checkpoint_fingerprint(checkpoint, hub_id=None):
    info = {"checkpoint": str(checkpoint), "hub_id": hub_id, "transformers": transformers.__version__,
            "torch": torch.__version__, "optuna": optuna.__version__, "attn_implementation": ATTN_IMPLEMENTATION}
    config = Path(checkpoint) / "config.json"
    if config.exists():
        info["config_sha256"] = hashlib.sha256(config.read_bytes()).hexdigest()[:16]
    elif hub_id:
        try:
            from huggingface_hub import model_info
            info["revision"] = model_info(hub_id).sha
        except Exception as error:
            info["revision"] = f"could not resolve: {error}"
    return info


def classical_fit_predict(estimator, params, texts, labels, train_idx, eval_idx, save_path=None):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC

    start = time.perf_counter()
    vectorizer = TfidfVectorizer(ngram_range=(1, params["ngram_max"]), min_df=params["min_df"],
                                 sublinear_tf=params["sublinear_tf"],
                                 stop_words=None if params["stop_words"] == "none" else "english")
    class_weight = None if params["class_weighting"] == "none" else "balanced"
    if estimator == "linear_svc":
        model = LinearSVC(C=params["C"], loss=params["loss"], class_weight=class_weight,
                          max_iter=5000, random_state=SEED)
    else:
        model = LogisticRegression(C=params["C"], class_weight=class_weight, max_iter=3000, random_state=SEED)
    pipeline = Pipeline([("tfidf", vectorizer), ("model", model)])
    build_seconds = time.perf_counter() - start

    start = time.perf_counter(); pipeline.fit(texts[train_idx], labels[train_idx]); fit_seconds = time.perf_counter() - start
    start = time.perf_counter(); y_pred = pipeline.predict(texts[eval_idx]); predict_seconds = time.perf_counter() - start

    info = {"build_seconds": build_seconds, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
            "model_size": json.dumps({"n_features": len(pipeline["tfidf"].vocabulary_)})}
    if save_path is not None:
        Path(save_path).mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, Path(save_path) / "pipeline.joblib")
        info["model_bytes"] = directory_bytes(save_path)
    return labels[eval_idx], y_pred, info


def encode_dataset(dataset, checkpoint):
    tokenizer = transformers.AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        # Llama-3.2 has no pad token; Qwen3 has one.
        tokenizer.pad_token = tokenizer.eos_token
    # No padding here: batches are padded on collation.
    encoded = dataset.map(lambda batch: tokenizer(batch[TEXT_COLUMN], truncation=True, max_length=MAX_LEN),
                          batched=True)
    return tokenizer, encoded


def build_model(model_name, params, n_classes, label_names):
    spec = MODELS[model_name]
    id2label = dict(enumerate(label_names))
    label2id = {name: i for i, name in id2label.items()}

    # Seeded before loading so the new classification head starts identically in every fit.
    transformers.set_seed(SEED)
    if spec["family"] == "plm":
        return transformers.AutoModelForSequenceClassification.from_pretrained(
            spec["checkpoint"], num_labels=n_classes, id2label=id2label, label2id=label2id)

    from peft import LoraConfig, TaskType, get_peft_model

    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        spec["checkpoint"], num_labels=n_classes, id2label=id2label, label2id=label2id,
        dtype=torch.bfloat16, attn_implementation=ATTN_IMPLEMENTATION)
    # The cache is only needed for generation and costs memory here.
    model.config.use_cache = False
    peft_config = LoraConfig(task_type=TaskType.SEQ_CLS, r=params["lora_r"], lora_alpha=params["lora_alpha"],
                             lora_dropout=params["lora_dropout"],
                             target_modules=LORA_TARGETS[params["target_modules"]])
    model = get_peft_model(model, peft_config)
    if spec.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    if not any("score" in name for name in trainable):
        raise RuntimeError("the classification head is frozen")
    return model


def neural_fit_predict(model_name, params, tokenizer, encoded, train_idx, eval_idx, output_dir, save_path=None):
    label_names = encoded.features["label"].names
    train_split, eval_split = encoded.select(train_idx), encoded.select(eval_idx)
    num_epochs = min(params["num_epochs"], SMOKE_MAX_EPOCHS) if SMOKE_MAX_EPOCHS else params["num_epochs"]

    start = time.perf_counter()
    model = build_model(model_name, params, len(label_names), label_names)
    model.config.pad_token_id = tokenizer.pad_token_id
    weights = class_weights(np.array(train_split["label"]), len(label_names), params["class_weighting"])
    if weights is not None:
        weights = torch.tensor(weights)

    def weighted_loss(outputs, labels, num_items_in_batch=None):
        logits = outputs.logits.float()
        weight = weights.to(logits.device) if weights is not None else None
        return torch.nn.functional.cross_entropy(logits, labels, weight=weight)

    args = transformers.TrainingArguments(
        output_dir=str(output_dir), per_device_train_batch_size=params["batch_size"],
        per_device_eval_batch_size=EVAL_BATCH_SIZE, learning_rate=params["learning_rate"],
        num_train_epochs=num_epochs,
        lr_scheduler_type=params.get("scheduler", LR_SCHEDULER),
        warmup_ratio=params.get("warmup_ratio", WARMUP_RATIO),
        weight_decay=params.get("weight_decay", WEIGHT_DECAY),
        eval_strategy="no", save_strategy="no", logging_strategy="no",
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        use_cpu=not torch.cuda.is_available(), report_to=[], seed=SEED)
    trainer = transformers.Trainer(model=model, args=args, train_dataset=train_split,
                                   data_collator=transformers.DataCollatorWithPadding(tokenizer),
                                   processing_class=tokenizer, compute_loss_func=weighted_loss)
    build_seconds = time.perf_counter() - start

    start = time.perf_counter(); trainer.train(); fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    logits = trainer.predict(eval_split).predictions
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    predict_seconds = time.perf_counter() - start

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info = {"build_seconds": build_seconds, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
            "model_size": json.dumps({"total_parameters": total, "trainable_parameters": trainable})}
    if save_path is not None:
        Path(save_path).mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        info["model_bytes"] = directory_bytes(save_path)

    # Trainer holds reference cycles; without this the previous model stays on the GPU.
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if isinstance(logits, tuple):
        logits = logits[0]
    return np.array(eval_split["label"]), np.argmax(logits, axis=1), info


def run_outer_fold(model_name, suggest, fit_predict, label_names, split, outer_fold, n_trials=0):
    spec = MODELS[model_name]
    n_trials = n_trials or N_TRIALS[spec["family"]]
    out = job_dir(model_name, outer_fold)
    if (out / "DONE").exists():
        print(f"{model_name} fold {outer_fold} is already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    inner_splits = split["inner"]
    print(f"{model_name} outer fold {outer_fold}: {len(split['train_idx'])} train, {len(split['test_idx'])} test")

    def objective(trial):
        params = suggest(trial)

        # TPE can draw a point it has already tried; reuse that score instead of training again.
        for previous in trial.study.get_trials(deepcopy=False, states=[TrialState.COMPLETE]):
            if previous.params == trial.params:
                for key in ["macro_scores", "weighted_scores", "micro_scores"]:
                    trial.set_user_attr(key, previous.user_attrs[key])
                trial.set_user_attr("duplicate_of", previous.number + 1)
                trial.set_user_attr("trial_seconds", 0.0)
                return previous.value

        macro_scores, weighted_scores, micro_scores = [], [], []
        start = time.perf_counter()
        for inner_fold, inner in enumerate(inner_splits, start=1):
            y_true, y_pred, _ = fit_predict(params, inner["train_idx"], inner["valid_idx"])
            macro_f1, weighted_f1, micro_f1 = f1_scores(y_true, y_pred)
            macro_scores.append(macro_f1)
            weighted_scores.append(weighted_f1)
            micro_scores.append(micro_f1)
            trial.set_user_attr("macro_scores", macro_scores)
            trial.set_user_attr("weighted_scores", weighted_scores)
            trial.set_user_attr("micro_scores", micro_scores)
            trial.set_user_attr("trial_seconds", time.perf_counter() - start)

            # Pruning compares mean macro-F1 after whole inner folds, never after epochs.
            trial.report(float(np.mean(macro_scores)), inner_fold)
            if inner_fold < len(inner_splits) and trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(macro_scores))

    study_seed = SEED + 100 * outer_fold + spec["number"]
    sampler = optuna.samplers.TPESampler(seed=study_seed, n_startup_trials=N_STARTUP_TRIALS)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=N_STARTUP_TRIALS, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner,
                                storage=f"sqlite:///{out / 'study.db'}",
                                study_name=f"{model_name}_fold{outer_fold:02d}", load_if_exists=True)

    finished = [TrialState.COMPLETE, TrialState.PRUNED]
    done_before = len(study.get_trials(states=finished))
    start = time.perf_counter()
    if done_before < n_trials:
        study.optimize(objective, n_trials=n_trials - done_before, n_jobs=1, show_progress_bar=False)
    search_seconds = time.perf_counter() - start
    trials = study.get_trials(states=finished)[:n_trials]
    # The same rule as idxmax in the results notebook.
    best_trial = max([t for t in trials if t.state == TrialState.COMPLETE], key=lambda t: t.value)
    best_params = suggest(optuna.trial.FixedTrial(best_trial.params))

    search_rows, inner_rows = [], []
    for trial in trials:
        macro_scores = trial.user_attrs["macro_scores"]
        weighted_scores = trial.user_attrs["weighted_scores"]
        micro_scores = trial.user_attrs["micro_scores"]
        complete = trial.state == TrialState.COMPLETE
        common = {
            "model": model_name, "outer_fold": outer_fold, "trial": trial.number + 1,
            "parameters": json.dumps(trial.params, sort_keys=True), "study_seed": study_seed,
            "selected": trial.number == best_trial.number,
        }
        # Pruned trials keep their partial inner scores in inner_results but get no mean.
        search_rows.append({**common,
                            "inner_macro_f1": np.mean(macro_scores) if complete else np.nan,
                            "inner_weighted_f1": np.mean(weighted_scores) if complete else np.nan,
                            "inner_micro_f1": np.mean(micro_scores) if complete else np.nan,
                            "state": trial.state.name, "completed_inner_folds": len(macro_scores),
                            "duplicate_of": trial.user_attrs.get("duplicate_of"),
                            "trial_seconds": trial.user_attrs.get("trial_seconds")})
        scores = zip(macro_scores, weighted_scores, micro_scores)
        for inner_fold, (macro_f1, weighted_f1, micro_f1) in enumerate(scores, start=1):
            inner_rows.append({**common, "inner_fold": inner_fold, "inner_macro_f1": macro_f1,
                               "inner_weighted_f1": weighted_f1, "inner_micro_f1": micro_f1})

    print(f"best inner macro-F1 {best_trial.value:.4f} after {len(trials)} trials, "
          f"{sum(t.state == TrialState.PRUNED for t in trials)} pruned")

    y_true, y_pred, info = fit_predict(best_params, split["train_idx"], split["test_idx"], save_path=out / "model")
    if len(np.unique(y_pred)) == 1:
        print("WARNING: the outer model predicts a single class for every item")

    run_rows = [{
        "model": model_name, "outer_fold": outer_fold,
        "selected_parameters": json.dumps(best_trial.params, sort_keys=True),
        "selected_inner_macro_f1": best_trial.value,
        "selected_inner_weighted_f1": np.mean(best_trial.user_attrs["weighted_scores"]),
        "selected_inner_micro_f1": np.mean(best_trial.user_attrs["micro_scores"]),
        "optuna_trials": len(trials), "startup_trials": N_STARTUP_TRIALS,
        "sampler": "TPE", "study_seed": study_seed, "pruning": "MedianPruner between inner folds",
        "search_seconds": search_seconds, "fit_seconds": info["fit_seconds"], "predict_seconds": info["predict_seconds"],
        "family": spec["family"], "training_parameters": json.dumps(best_params, sort_keys=True),
        "pruned_trials": sum(t.state == TrialState.PRUNED for t in trials),
        "duplicate_trials": sum("duplicate_of" in t.user_attrs for t in trials),
        "resumed": done_before > 0, "smoke_max_epochs": SMOKE_MAX_EPOCHS,
        "gradient_checkpointing": spec.get("gradient_checkpointing", False),
        "n_train": len(split["train_idx"]), "n_test": len(split["test_idx"]),
        "build_seconds": info["build_seconds"], "model_bytes": info.get("model_bytes"),
        "model_size": info["model_size"],
        "environment": json.dumps(checkpoint_fingerprint(spec.get("checkpoint", "n/a"), spec.get("hub_id"))),
    }]

    metric_rows = []
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(len(label_names)), average=None, zero_division=0)
    for class_id, class_name in enumerate(label_names):
        metric_rows.append({"model": model_name, "outer_fold": outer_fold, "row": class_name,
                            "precision": precision[class_id], "recall": recall[class_id], "f1": f1[class_id],
                            "support": support[class_id]})
    for average in ["macro", "weighted", "micro"]:
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=average, zero_division=0)
        metric_rows.append({"model": model_name, "outer_fold": outer_fold, "row": f"{average} avg",
                            "precision": p, "recall": r, "f1": f, "support": len(y_true)})

    pd.DataFrame(search_rows).to_csv(out / "search_history.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(out / "inner_results.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(out / "fold_metrics.csv", index=False)
    pd.DataFrame(run_rows).to_csv(out / "runs.csv", index=False)
    pd.DataFrame({"row_index": split["test_idx"], "y_true": [label_names[i] for i in y_true],
                  "y_pred": [label_names[i] for i in y_pred]}).to_csv(out / "predictions.csv", index=False)
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))

    macro_f1, weighted_f1, micro_f1 = f1_scores(y_true, y_pred)
    print(f"outer macro-F1 {macro_f1:.4f}, weighted-F1 {weighted_f1:.4f}, micro-F1 {micro_f1:.4f}")
    return pd.DataFrame(run_rows), pd.DataFrame(metric_rows)


def encoder_space(trial):
    """640 points. The ranges are argued in the report."""
    return {
        "learning_rate": trial.suggest_categorical("learning_rate", [1e-5, 2e-5, 3e-5, 5e-5]),
        "num_epochs": trial.suggest_int("num_epochs", 8, 24, step=4),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32]),
        "class_weighting": trial.suggest_categorical("class_weighting", ["none", "balanced"]),
        "weight_decay": trial.suggest_categorical("weight_decay", [0.01, 0.1]),
        "scheduler": trial.suggest_categorical("scheduler", ["linear", "cosine"]),
        "warmup_ratio": trial.suggest_categorical("warmup_ratio", [0.0, 0.1]),
    }


def llm_space(trial):
    """5,760 points. lora_alpha is tied to 2*r and dropout stays at 0.05."""
    lora_r = trial.suggest_categorical("lora_r", [8, 16, 32])
    return {
        "learning_rate": 10 ** trial.suggest_float("lr_exp", -4.3, -3.3, step=0.25),
        "lora_r": lora_r,
        "lora_alpha": 2 * lora_r,
        "lora_dropout": 0.05,
        "target_modules": trial.suggest_categorical("target_modules", ["attn", "attn_mlp"]),
        "num_epochs": trial.suggest_int("num_epochs", 2, 14, step=4),
        "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32]),
        "class_weighting": trial.suggest_categorical("class_weighting", ["none", "balanced"]),
        "weight_decay": trial.suggest_categorical("weight_decay", [0.01, 0.1]),
        "scheduler": trial.suggest_categorical("scheduler", ["linear", "cosine"]),
        "warmup_ratio": trial.suggest_categorical("warmup_ratio", [0.0, 0.1]),
    }


def classical_space(trial, estimator):
    """2,112 points for the SVM, 1,056 for logistic regression. C uses half-decade steps."""
    params = {
        "ngram_max": trial.suggest_categorical("ngram_max", [1, 2, 3]),
        "min_df": trial.suggest_categorical("min_df", [1, 2, 3, 5]),
        "sublinear_tf": trial.suggest_categorical("sublinear_tf", [True, False]),
        "stop_words": trial.suggest_categorical("stop_words", ["none", "english"]),
        "C": 10 ** trial.suggest_float("C_exp", -3, 2, step=0.5),
        "class_weighting": trial.suggest_categorical("class_weighting", ["none", "balanced"]),
    }
    if estimator == "linear_svc":
        params["loss"] = trial.suggest_categorical("loss", ["hinge", "squared_hinge"])
    return params


class GridProbe:
    """Stands in for a trial and records what the space offers."""

    def __init__(self):
        self.values = {}

    def suggest_categorical(self, name, choices):
        self.values[name] = list(choices)
        return choices[0]

    def suggest_int(self, name, low, high, step=1):
        self.values[name] = list(range(low, high + 1, step))
        return low

    def suggest_float(self, name, low, high, step=None):
        count = int(round((high - low) / step)) + 1
        self.values[name] = [round(low + step * index, 10) for index in range(count)]
        return low


def search_grid(model_name):
    probe = GridProbe()
    search_space(model_name)(probe)
    return probe.values


def search_space(model_name):
    """One space per model, shared by the inner searches and the flat search."""
    spec = MODELS[model_name]
    if spec["family"] == "plm":
        return encoder_space
    if spec["family"] == "llm":
        return llm_space
    return lambda trial: classical_space(trial, spec["estimator"])


def grid_size(model_name):
    size = 1
    for values in search_grid(model_name).values():
        size *= len(values)
    return size


def load_flat_folds():
    with open(SPLIT_ROOT / "flat_folds.json") as handle:
        return json.load(handle)["folds"]


def run_flat_search(model_name, suggest, fit_predict, label_names, flat_folds, n_trials=0):
    """One flat 3-fold CV over the whole development set. It selects the configuration the final
    model is trained with; its scores are a selection record, not performance."""
    spec = MODELS[model_name]
    n_trials = n_trials or N_TRIALS[spec["family"]]
    out = ARTIFACT_ROOT / "flat_search" / model_name
    if (out / "DONE").exists():
        print(f"{model_name} flat search is already done")
        return
    out.mkdir(parents=True, exist_ok=True)
    print(f"{model_name}: flat {len(flat_folds)}-fold search over {n_trials} trials")

    def objective(trial):
        params = suggest(trial)

        for previous in trial.study.get_trials(deepcopy=False, states=[TrialState.COMPLETE]):
            if previous.params == trial.params:
                for key in ["fold_metrics", "macro_scores"]:
                    trial.set_user_attr(key, previous.user_attrs[key])
                trial.set_user_attr("duplicate_of", previous.number + 1)
                trial.set_user_attr("trial_seconds", 0.0)
                return previous.value

        fold_metrics, macro_scores = [], []
        start = time.perf_counter()
        for fold, split in enumerate(flat_folds, start=1):
            y_true, y_pred, _ = fit_predict(params, split["train_idx"], split["valid_idx"])
            scores = all_metrics(y_true, y_pred)
            scores["fold"] = fold
            scores["n_eval"] = len(y_true)
            fold_metrics.append(scores)
            macro_scores.append(scores["macro_f1"])
            trial.set_user_attr("fold_metrics", fold_metrics)
            trial.set_user_attr("macro_scores", macro_scores)
            trial.set_user_attr("trial_seconds", time.perf_counter() - start)

            trial.report(float(np.mean(macro_scores)), fold)
            if fold < len(flat_folds) and trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(macro_scores))

    study_seed = SEED + spec["number"]
    sampler = optuna.samplers.TPESampler(seed=study_seed, n_startup_trials=N_STARTUP_TRIALS)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=N_STARTUP_TRIALS, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner,
                                storage=f"sqlite:///{out / 'study.db'}",
                                study_name=f"{model_name}_flat", load_if_exists=True)

    finished = [TrialState.COMPLETE, TrialState.PRUNED]
    done_before = len(study.get_trials(states=finished))
    start = time.perf_counter()
    if done_before < n_trials:
        study.optimize(objective, n_trials=n_trials - done_before, n_jobs=1, show_progress_bar=False)
    search_seconds = time.perf_counter() - start
    trials = study.get_trials(states=finished)[:n_trials]
    best_trial = max([t for t in trials if t.state == TrialState.COMPLETE], key=lambda t: t.value)
    best_params = suggest(optuna.trial.FixedTrial(best_trial.params))

    rows = []
    for trial in trials:
        complete = trial.state == TrialState.COMPLETE
        row = {"model": model_name, "trial": trial.number + 1,
               "parameters": json.dumps(trial.params, sort_keys=True),
               "training_parameters": json.dumps(suggest(optuna.trial.FixedTrial(trial.params)),
                                                 sort_keys=True, default=str),
               "state": trial.state.name, "selected": trial.number == best_trial.number,
               "completed_folds": len(trial.user_attrs["fold_metrics"]),
               "duplicate_of": trial.user_attrs.get("duplicate_of"),
               "trial_seconds": trial.user_attrs.get("trial_seconds"),
               "support": sum(f["n_eval"] for f in trial.user_attrs["fold_metrics"])}
        # Pruned trials get no mean, so they cannot win against trials that finished all folds.
        for metric in ["macro_precision", "macro_recall", "macro_f1", "weighted_precision",
                       "weighted_recall", "weighted_f1", "micro_precision", "micro_recall", "micro_f1"]:
            values = [f[metric] for f in trial.user_attrs["fold_metrics"]]
            row[f"{metric}_mean"] = np.mean(values) if complete else np.nan
            row[f"{metric}_sd"] = np.std(values, ddof=1) if complete else np.nan
            row[f"{metric}_folds"] = json.dumps([round(float(v), 4) for v in values])
        rows.append(row)

    pd.DataFrame(rows).to_csv(out / "trials.csv", index=False)
    with open(out / "winner.json", "w") as handle:
        json.dump({"model": model_name, "family": spec["family"],
                   "selected_parameters": best_trial.params, "training_parameters": best_params,
                   "mean_macro_f1": best_trial.value, "n_trials": len(trials),
                   "pruned_trials": sum(t.state == TrialState.PRUNED for t in trials),
                   "duplicate_trials": sum("duplicate_of" in t.user_attrs for t in trials),
                   "search_seconds": search_seconds, "study_seed": study_seed,
                   "environment": checkpoint_fingerprint(spec.get("checkpoint", "n/a"), spec.get("hub_id"))},
                  handle, indent=2, default=str)
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"{model_name}: winner {json.dumps(best_trial.params, sort_keys=True)} "
          f"at mean macro-F1 {best_trial.value:.4f}")
    return pd.DataFrame(rows)
