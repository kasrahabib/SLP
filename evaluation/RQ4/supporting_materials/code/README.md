# RQ4 — nested cross-validation and the final flat search

Ten outer folds for measurement and three inner folds for the hyperparameter search, following `nested_cv_iris_student_example.ipynb`. Six models, two per family: linear SVM and logistic regression, BERT-base-cased and DeBERTa-v3-base, Qwen3-4B and Llama-3.2-3B-Instruct. Macro-F1 selects; weighted and micro precision, recall and F1 are recorded. A separate flat 3-fold search over the whole development set chooses the hyperparameters of the final models.

## Layout

```
rq4_nested/
  nested_cv_common.py          constants, data loading, training, the per-fold search and the flat search
  requirements.txt             direct dependencies; the full freeze ships beside the results
  notebooks/
    01_make_folds.ipynb        builds split_definitions/folds.json and flat_folds.json, and checks them
    02_near_duplicates.ipynb   near-duplicate pairs across outer fold boundaries
    03_results.ipynb           main tables, the flat-search table and the search space
    04_final_models.ipynb      one final model per model on all rows
    05_final_search.ipynb      the flat 3-fold search, one model per run
  models/
    svm.ipynb                  one outer fold of one model: search space, inner search,
    logistic_regression.ipynb  refit and outer evaluation
    bert_base_cased.ipynb
    deberta_v3_base.ipynb
    qwen3_4b.ipynb
    llama32_3b.ipynb
  scripts/
    run_all.sh                 the full run, one papermill job per model and outer fold
    preflight.sh               short checks on the GPU machine before the full run
    status.sh                  progress of the running queues
```

Results go to `artifacts_nested/` next to `rq4_nested/`:

```
artifacts_nested/
  split_definitions/           folds.json, flat_folds.json
  jobs/<model>/fold<NN>/       one nested job: CSVs, study.db, predictions.csv, the model, DONE
  flat_search/<model>/         one flat search: trials.csv, winner.json, study.db, DONE
  timing/                      one .start and .end per worker, for the wall-clock numbers
  runs.csv, fold_metrics.csv, search_history.csv, inner_results.csv
```

## Environment variables

| Variable | Purpose |
|---|---|
| `RQ4_ROOT` | project root, if it is not found automatically |
| `RQ4_BERT_CKPT`, `RQ4_DEBERTA_CKPT`, `RQ4_QWEN_CKPT`, `RQ4_LLAMA_CKPT` | local model copies |
| `RQ4_ATTN_IMPL` | `eager` (default) or `sdpa` for the LLMs |
| `RQ4_ALLOW_CUDNN_SDP` | `1` turns cuDNN attention back on |
| `RQ4_SUFFIX` | artifact directory suffix, used by the preflight |
| `RQ4_SMOKE_MAX_EPOCHS` | caps training epochs, used by the preflight only |
