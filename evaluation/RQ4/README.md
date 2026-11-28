# RQ4: nested cross-validation and flat search, results

Tables are built by `RQ4_main_analysis.ipynb`; the four underlying CSVs are in `artifacts_nested/`.

---

## 1. Main Table 1: Hyperparameter-selection stability


| Model        | Most frequent configuration                                                     | Selected in | Distinct winners | Spread of winners' inner macro-F1 | Mean inner macro-F1 |
| ------------ | ------------------------------------------------------------------------------- | ----------- | ---------------- | --------------------------------- | ------------------- |
| SVM          | C=1, unigrams, min_df=1, no stop words, sublinear, squared hinge, balanced      | 4/10        | 6                | 0.0244                            | 0.7387              |
| LogReg       | C=10, unigrams, min_df=1, no stop words, sublinear, balanced                    | 2/10        | 8                | 0.0267                            | 0.7399              |
| BERT         | lr 2e-5, 20 epochs, batch 16, cosine, warmup 0.1, wd 0.01, no weighting         | 1/10        | 10               | 0.0186                            | 0.8818              |
| DeBERTa      | lr 3e-5, 16 epochs, batch 16, cosine, warmup 0.0, wd 0.1, no weighting          | 1/10        | 10               | 0.0150                            | 0.9024              |
| Qwen3-4B     | lr 2.8e-4, r=32, attn, 6 epochs, batch 8, linear, warmup 0.0, wd 0.01, balanced | 1/10        | 10               | 0.0151                            | 0.8928              |
| Llama-3.2-3B | lr 2.8e-4, r=16, attn, 6 epochs, batch 8, linear, warmup 0.0, wd 0.01, balanced | 1/10        | 10               | 0.0213                            | 0.8991              |


---

## 2. Main Table 2: Overall performance

Mean ± SD across the ten outer folds. Predictions are not pooled. Support is 3,738 in every row.
All nine metrics are listed, including the three micro columns.


| Model                 | Macro-P       | Macro-R       | Macro-F1          | Weighted-P    | Weighted-R    | Weighted-F1   | Micro-P       | Micro-R       | Micro-F1      |
| --------------------- | ------------- | ------------- | ----------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- |
| **DeBERTa-v3-base**   | 0.935 ± 0.012 | 0.913 ± 0.020 | **0.921 ± 0.014** | 0.948 ± 0.006 | 0.947 ± 0.006 | 0.947 ± 0.006 | 0.947 ± 0.006 | 0.947 ± 0.006 | 0.947 ± 0.006 |
| Qwen3-4B              | 0.921 ± 0.019 | 0.901 ± 0.031 | 0.907 ± 0.022     | 0.937 ± 0.018 | 0.935 ± 0.018 | 0.935 ± 0.018 | 0.935 ± 0.018 | 0.935 ± 0.018 | 0.935 ± 0.018 |
| BERT-base-cased       | 0.912 ± 0.026 | 0.887 ± 0.018 | 0.894 ± 0.019     | 0.928 ± 0.014 | 0.926 ± 0.014 | 0.926 ± 0.014 | 0.926 ± 0.014 | 0.926 ± 0.014 | 0.926 ± 0.014 |
| Llama-3.2-3B-Instruct | 0.906 ± 0.057 | 0.875 ± 0.052 | 0.886 ± 0.052     | 0.936 ± 0.015 | 0.936 ± 0.015 | 0.935 ± 0.015 | 0.936 ± 0.015 | 0.936 ± 0.015 | 0.936 ± 0.015 |
| SVM                   | 0.785 ± 0.053 | 0.740 ± 0.045 | 0.755 ± 0.043     | 0.833 ± 0.019 | 0.832 ± 0.018 | 0.830 ± 0.018 | 0.832 ± 0.018 | 0.832 ± 0.018 | 0.832 ± 0.018 |
| Logistic regression   | 0.781 ± 0.057 | 0.733 ± 0.043 | 0.750 ± 0.047     | 0.822 ± 0.021 | 0.820 ± 0.022 | 0.818 ± 0.022 | 0.820 ± 0.022 | 0.820 ± 0.022 | 0.820 ± 0.022 |


---

## 3. Main Table 3: Per class

### F1


| Class | N   | SVM           | LogReg        | BERT          | DeBERTa           | Qwen          | Llama             |
| ----- | --- | ------------- | ------------- | ------------- | ----------------- | ------------- | ----------------- |
| US    | 973 | 0.878 ± 0.008 | 0.869 ± 0.034 | 0.942 ± 0.016 | **0.960 ± 0.005** | 0.947 ± 0.024 | 0.950 ± 0.019     |
| O     | 969 | 0.842 ± 0.028 | 0.832 ± 0.027 | 0.937 ± 0.016 | **0.959 ± 0.014** | 0.943 ± 0.022 | 0.945 ± 0.016     |
| SE    | 535 | 0.866 ± 0.047 | 0.864 ± 0.037 | 0.949 ± 0.026 | **0.968 ± 0.014** | 0.955 ± 0.015 | 0.965 ± 0.012     |
| PE    | 348 | 0.844 ± 0.059 | 0.828 ± 0.060 | 0.942 ± 0.041 | **0.954 ± 0.030** | 0.952 ± 0.031 | 0.953 ± 0.034     |
| LF    | 325 | 0.765 ± 0.054 | 0.733 ± 0.069 | 0.893 ± 0.038 | **0.914 ± 0.027** | 0.906 ± 0.039 | 0.898 ± 0.043     |
| MN    | 209 | 0.798 ± 0.090 | 0.765 ± 0.066 | 0.906 ± 0.071 | **0.934 ± 0.040** | 0.928 ± 0.035 | 0.894 ± 0.050     |
| FT    | 191 | 0.790 ± 0.065 | 0.786 ± 0.068 | 0.898 ± 0.059 | 0.932 ± 0.035     | 0.922 ± 0.040 | **0.933 ± 0.027** |
| L     | 98  | 0.630 ± 0.104 | 0.631 ± 0.122 | 0.816 ± 0.093 | **0.849 ± 0.085** | 0.827 ± 0.108 | 0.807 ± 0.079     |
| SC    | 75  | 0.484 ± 0.101 | 0.484 ± 0.110 | 0.748 ± 0.109 | **0.775 ± 0.096** | 0.756 ± 0.162 | 0.752 ± 0.128     |
| A     | 15  | 0.650 ± 0.388 | 0.713 ± 0.400 | 0.913 ± 0.144 | **0.967 ± 0.105** | 0.933 ± 0.141 | 0.767 ± 0.417     |


### Precision


| Class | N   | SVM           | LogReg        | BERT          | DeBERTa       | Qwen          | Llama         |
| ----- | --- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- |
| US    | 973 | 0.867 ± 0.017 | 0.869 ± 0.039 | 0.935 ± 0.017 | 0.963 ± 0.017 | 0.935 ± 0.029 | 0.941 ± 0.027 |
| O     | 969 | 0.813 ± 0.027 | 0.795 ± 0.027 | 0.924 ± 0.020 | 0.947 ± 0.017 | 0.940 ± 0.030 | 0.938 ± 0.031 |
| SE    | 535 | 0.866 ± 0.070 | 0.863 ± 0.053 | 0.949 ± 0.035 | 0.964 ± 0.025 | 0.964 ± 0.036 | 0.970 ± 0.024 |
| PE    | 348 | 0.873 ± 0.075 | 0.864 ± 0.068 | 0.946 ± 0.045 | 0.960 ± 0.034 | 0.955 ± 0.039 | 0.958 ± 0.041 |
| LF    | 325 | 0.809 ± 0.066 | 0.755 ± 0.076 | 0.920 ± 0.038 | 0.923 ± 0.056 | 0.920 ± 0.047 | 0.902 ± 0.031 |
| MN    | 209 | 0.820 ± 0.091 | 0.782 ± 0.087 | 0.906 ± 0.090 | 0.947 ± 0.042 | 0.930 ± 0.049 | 0.904 ± 0.055 |
| FT    | 191 | 0.826 ± 0.104 | 0.828 ± 0.102 | 0.917 ± 0.071 | 0.932 ± 0.061 | 0.927 ± 0.071 | 0.925 ± 0.048 |
| L     | 98  | 0.716 ± 0.183 | 0.719 ± 0.182 | 0.875 ± 0.125 | 0.882 ± 0.068 | 0.879 ± 0.127 | 0.865 ± 0.066 |
| SC    | 75  | 0.561 ± 0.119 | 0.568 ± 0.129 | 0.826 ± 0.160 | 0.835 ± 0.138 | 0.814 ± 0.183 | 0.856 ± 0.122 |
| A     | 15  | 0.700 ± 0.422 | 0.767 ± 0.417 | 0.917 ± 0.180 | 1.000 ± 0.000 | 0.950 ± 0.158 | 0.800 ± 0.422 |


### Recall


| Class | N   | SVM           | LogReg        | BERT          | DeBERTa       | Qwen          | Llama         |
| ----- | --- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- |
| US    | 973 | 0.890 ± 0.024 | 0.869 ± 0.034 | 0.949 ± 0.024 | 0.958 ± 0.012 | 0.960 ± 0.028 | 0.959 ± 0.017 |
| O     | 969 | 0.874 ± 0.044 | 0.872 ± 0.036 | 0.950 ± 0.027 | 0.971 ± 0.017 | 0.946 ± 0.025 | 0.954 ± 0.016 |
| SE    | 535 | 0.869 ± 0.042 | 0.866 ± 0.032 | 0.950 ± 0.035 | 0.974 ± 0.022 | 0.948 ± 0.025 | 0.961 ± 0.014 |
| PE    | 348 | 0.819 ± 0.066 | 0.799 ± 0.079 | 0.940 ± 0.057 | 0.948 ± 0.038 | 0.951 ± 0.043 | 0.951 ± 0.052 |
| LF    | 325 | 0.732 ± 0.083 | 0.716 ± 0.085 | 0.870 ± 0.069 | 0.908 ± 0.046 | 0.895 ± 0.056 | 0.898 ± 0.074 |
| MN    | 209 | 0.780 ± 0.102 | 0.756 ± 0.083 | 0.909 ± 0.065 | 0.924 ± 0.060 | 0.928 ± 0.040 | 0.885 ± 0.060 |
| FT    | 191 | 0.764 ± 0.067 | 0.754 ± 0.071 | 0.884 ± 0.082 | 0.937 ± 0.065 | 0.921 ± 0.057 | 0.942 ± 0.030 |
| L     | 98  | 0.583 ± 0.125 | 0.571 ± 0.113 | 0.774 ± 0.111 | 0.826 ± 0.117 | 0.796 ± 0.134 | 0.766 ± 0.126 |
| SC    | 75  | 0.439 ± 0.121 | 0.427 ± 0.106 | 0.689 ± 0.083 | 0.734 ± 0.106 | 0.714 ± 0.156 | 0.686 ± 0.168 |
| A     | 15  | 0.650 ± 0.412 | 0.700 ± 0.422 | 0.950 ± 0.158 | 0.950 ± 0.158 | 0.950 ± 0.158 | 0.750 ± 0.425 |


---

## 4. Winning hyperparameters per outer fold

### SVM: 150 trials per fold, grid 2,112 points


| Fold | C    | n-grams | min_df | stop words | sublinear tf | loss          | weighting | inner macro-F1 |
| ---- | ---- | ------- | ------ | ---------- | ------------ | ------------- | --------- | -------------- |
| 1    | 3.16 | 1–2     | 2      | none       | yes          | squared hinge | balanced  | 0.7512         |
| 2    | 3.16 | 1–2     | 1      | english    | yes          | squared hinge | balanced  | 0.7425         |
| 3    | 3.16 | 1–2     | 1      | english    | yes          | squared hinge | balanced  | 0.7427         |
| 4    | 0.32 | 1       | 1      | none       | yes          | squared hinge | balanced  | 0.7268         |
| 5    | 1.00 | 1       | 1      | none       | yes          | squared hinge | balanced  | 0.7331         |
| 6    | 1.00 | 1–2     | 1      | none       | no           | squared hinge | balanced  | 0.7327         |
| 7    | 0.32 | 1       | 1      | none       | no           | squared hinge | balanced  | 0.7369         |
| 8    | 1.00 | 1       | 1      | none       | yes          | squared hinge | balanced  | 0.7400         |
| 9    | 1.00 | 1       | 1      | none       | yes          | squared hinge | balanced  | 0.7478         |
| 10   | 1.00 | 1       | 1      | none       | yes          | squared hinge | balanced  | 0.7337         |


### Logistic regression: 150 trials per fold, grid 1,056 points


| Fold | C     | n-grams | min_df | stop words | sublinear tf | weighting | inner macro-F1 |
| ---- | ----- | ------- | ------ | ---------- | ------------ | --------- | -------------- |
| 1    | 31.6  | 1       | 1      | none       | no           | balanced  | 0.7522         |
| 2    | 31.6  | 1       | 1      | none       | yes          | balanced  | 0.7360         |
| 3    | 31.6  | 1–2     | 2      | english    | yes          | balanced  | 0.7304         |
| 4    | 3.16  | 1       | 1      | none       | yes          | balanced  | 0.7255         |
| 5    | 10.0  | 1       | 1      | none       | yes          | balanced  | 0.7445         |
| 6    | 10.0  | 1       | 1      | none       | yes          | balanced  | 0.7379         |
| 7    | 100.0 | 1       | 1      | none       | yes          | balanced  | 0.7397         |
| 8    | 100.0 | 1       | 1      | none       | yes          | balanced  | 0.7347         |
| 9    | 3.16  | 1       | 1      | english    | yes          | balanced  | 0.7506         |
| 10   | 10.0  | 1       | 1      | none       | no           | balanced  | 0.7472         |


### BERT-base-cased: 40 trials per fold, grid 640 points


| Fold | learning rate | epochs | batch | scheduler | warmup | weight decay | weighting | inner macro-F1 |
| ---- | ------------- | ------ | ----- | --------- | ------ | ------------ | --------- | -------------- |
| 1    | 2e-5          | 24     | 32    | linear    | 0.1    | 0.1          | balanced  | 0.8847         |
| 2    | 1e-5          | 20     | 32    | linear    | 0.0    | 0.01         | balanced  | 0.8846         |
| 3    | 2e-5          | 16     | 16    | cosine    | 0.1    | 0.01         | balanced  | 0.8874         |
| 4    | 3e-5          | 16     | 16    | linear    | 0.1    | 0.1          | balanced  | 0.8823         |
| 5    | 1e-5          | 12     | 16    | cosine    | 0.0    | 0.1          | balanced  | 0.8832         |
| 6    | 3e-5          | 20     | 32    | linear    | 0.0    | 0.1          | balanced  | 0.8770         |
| 7    | 2e-5          | 16     | 32    | cosine    | 0.1    | 0.1          | balanced  | 0.8797         |
| 8    | 2e-5          | 20     | 16    | cosine    | 0.1    | 0.01         | none      | 0.8877         |
| 9    | 3e-5          | 16     | 32    | linear    | 0.1    | 0.01         | none      | 0.8819         |
| 10   | 2e-5          | 8      | 32    | linear    | 0.1    | 0.01         | balanced  | 0.8691         |


### DeBERTa-v3-base: 40 trials per fold, grid 640 points


| Fold | learning rate | epochs | batch | scheduler | warmup | weight decay | weighting | inner macro-F1 |
| ---- | ------------- | ------ | ----- | --------- | ------ | ------------ | --------- | -------------- |
| 1    | 2e-5          | 24     | 32    | cosine    | 0.1    | 0.1          | balanced  | 0.9043         |
| 2    | 3e-5          | 16     | 16    | cosine    | 0.0    | 0.1          | none      | 0.9089         |
| 3    | 5e-5          | 8      | 32    | linear    | 0.1    | 0.1          | balanced  | 0.9075         |
| 4    | 3e-5          | 8      | 16    | cosine    | 0.0    | 0.1          | none      | 0.9036         |
| 5    | 5e-5          | 16     | 32    | linear    | 0.0    | 0.1          | none      | 0.8974         |
| 6    | 5e-5          | 8      | 32    | cosine    | 0.1    | 0.01         | balanced  | 0.8938         |
| 7    | 3e-5          | 16     | 16    | cosine    | 0.1    | 0.01         | balanced  | 0.9003         |
| 8    | 3e-5          | 20     | 32    | cosine    | 0.0    | 0.01         | none      | 0.9050         |
| 9    | 3e-5          | 16     | 16    | linear    | 0.0    | 0.1          | none      | 0.9016         |
| 10   | 2e-5          | 24     | 16    | cosine    | 0.1    | 0.01         | none      | 0.9015         |


### Qwen3-4B: 40 trials per fold, grid 5,760 points, LoRA, gradient checkpointing


| Fold | learning rate | r   | target   | epochs | batch | scheduler | warmup | weight decay | weighting | inner macro-F1 |
| ---- | ------------- | --- | -------- | ------ | ----- | --------- | ------ | ------------ | --------- | -------------- |
| 1    | 2.8e-4        | 8   | attn     | 6      | 8     | cosine    | 0.1    | 0.1          | none      | 0.8937         |
| 2    | 5.0e-4        | 8   | attn     | 10     | 8     | linear    | 0.1    | 0.1          | balanced  | 0.8931         |
| 3    | 2.8e-4        | 16  | attn     | 6      | 16    | cosine    | 0.0    | 0.1          | balanced  | 0.8973         |
| 4    | 2.8e-4        | 8   | attn     | 10     | 8     | cosine    | 0.1    | 0.1          | balanced  | 0.8974         |
| 5    | 1.6e-4        | 32  | attn+mlp | 6      | 16    | linear    | 0.1    | 0.1          | balanced  | 0.8953         |
| 6    | 1.6e-4        | 16  | attn+mlp | 10     | 16    | linear    | 0.1    | 0.1          | balanced  | 0.8883         |
| 7    | 5.0e-4        | 8   | attn+mlp | 2      | 16    | cosine    | 0.1    | 0.1          | none      | 0.8842         |
| 8    | 5.0e-4        | 8   | attn     | 6      | 16    | cosine    | 0.1    | 0.01         | none      | 0.8936         |
| 9    | 2.8e-4        | 32  | attn     | 6      | 8     | linear    | 0.0    | 0.01         | balanced  | 0.8993         |
| 10   | 1.6e-4        | 16  | attn     | 14     | 8     | linear    | 0.1    | 0.1          | balanced  | 0.8864         |


### Llama-3.2-3B-Instruct: 40 trials per fold, grid 5,760 points, LoRA, gradient checkpointing


| Fold | learning rate | r   | target   | epochs | batch | scheduler | warmup | weight decay | weighting | inner macro-F1 |
| ---- | ------------- | --- | -------- | ------ | ----- | --------- | ------ | ------------ | --------- | -------------- |
| 1    | 2.8e-4        | 8   | attn     | 6      | 16    | cosine    | 0.1    | 0.01         | none      | 0.8955         |
| 2    | 2.8e-4        | 16  | attn     | 6      | 16    | cosine    | 0.1    | 0.1          | none      | 0.9008         |
| 3    | 1.6e-4        | 16  | attn     | 6      | 8     | linear    | 0.0    | 0.01         | none      | 0.9030         |
| 4    | 2.8e-4        | 8   | attn     | 6      | 8     | cosine    | 0.0    | 0.1          | balanced  | 0.8984         |
| 5    | 2.8e-4        | 16  | attn     | 6      | 8     | linear    | 0.0    | 0.01         | balanced  | 0.9114         |
| 6    | 5.0e-4        | 8   | attn+mlp | 6      | 8     | cosine    | 0.1    | 0.1          | balanced  | 0.9023         |
| 7    | 5.0e-4        | 16  | attn     | 6      | 32    | cosine    | 0.1    | 0.01         | balanced  | 0.8951         |
| 8    | 2.8e-4        | 16  | attn+mlp | 6      | 8     | linear    | 0.1    | 0.01         | none      | 0.8962         |
| 9    | 8.9e-5        | 32  | attn     | 14     | 8     | linear    | 0.1    | 0.01         | balanced  | 0.8979         |
| 10   | 1.6e-4        | 32  | attn+mlp | 10     | 16    | cosine    | 0.0    | 0.1          | none      | 0.8900         |


---

## 5. Flat 3-fold search

One search per model on the whole development set, same space, same budget, same objective. It
produces the single configuration each final model is trained with (plan §5.3).


| Model        | Winning configuration                                                             | Winning trial |
| ------------ | --------------------------------------------------------------------------------- | ------------- |
| SVM          | C=3.16, 1–2-grams, min_df=1, no stop words, no sublinear, squared hinge, balanced | 97 of 150     |
| LogReg       | C=31.6, unigrams, min_df=1, no stop words, sublinear, balanced                    | 60 of 150     |
| BERT         | lr 1e-5, 12 epochs, batch 16, linear, warmup 0.1, wd 0.1, balanced                | 1 of 40       |
| DeBERTa      | lr 2e-5, 16 epochs, batch 16, cosine, warmup 0.0, wd 0.1, balanced                | 37 of 40      |
| Qwen3-4B     | lr 5.0e-4, r=8, attn, 6 epochs, batch 8, linear, warmup 0.1, wd 0.01, balanced    | 15 of 40      |
| Llama-3.2-3B | lr 1.6e-4, r=32, attn, 10 epochs, batch 8, linear, warmup 0.0, wd 0.1, balanced   | 32 of 40      |


Scores of those winning configurations, mean ± SD over the three validation folds, support 3,738:


| Model        | Macro-P       | Macro-R       | Macro-F1      | Weighted-P    | Weighted-R    | Weighted-F1   | Micro-P       | Micro-R       | Micro-F1      |
| ------------ | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- | ------------- |
| DeBERTa      | 0.919 ± 0.024 | 0.893 ± 0.018 | 0.904 ± 0.013 | 0.940 ± 0.003 | 0.940 ± 0.003 | 0.939 ± 0.003 | 0.940 ± 0.003 | 0.940 ± 0.003 | 0.940 ± 0.003 |
| Llama-3.2-3B | 0.924 ± 0.013 | 0.891 ± 0.025 | 0.904 ± 0.012 | 0.932 ± 0.002 | 0.932 ± 0.002 | 0.931 ± 0.001 | 0.932 ± 0.002 | 0.932 ± 0.002 | 0.932 ± 0.002 |
| Qwen3-4B     | 0.910 ± 0.020 | 0.895 ± 0.013 | 0.900 ± 0.018 | 0.930 ± 0.006 | 0.930 ± 0.007 | 0.929 ± 0.007 | 0.930 ± 0.007 | 0.930 ± 0.007 | 0.930 ± 0.007 |
| BERT         | 0.904 ± 0.019 | 0.885 ± 0.010 | 0.892 ± 0.013 | 0.923 ± 0.006 | 0.923 ± 0.006 | 0.923 ± 0.006 | 0.923 ± 0.006 | 0.923 ± 0.006 | 0.923 ± 0.006 |
| SVM          | 0.828 ± 0.014 | 0.703 ± 0.027 | 0.748 ± 0.018 | 0.822 ± 0.005 | 0.820 ± 0.002 | 0.816 ± 0.003 | 0.820 ± 0.002 | 0.820 ± 0.002 | 0.820 ± 0.002 |
| LogReg       | 0.801 ± 0.008 | 0.713 ± 0.028 | 0.746 ± 0.018 | 0.815 ± 0.009 | 0.816 ± 0.009 | 0.813 ± 0.009 | 0.816 ± 0.009 | 0.816 ± 0.009 | 0.816 ± 0.009 |


**These scores are a selection record, not performance.** The same data chose and scored the
configuration.

Budget spent per model, since the nominal 40 or 150 trials are not 40 or 150 evaluations:


| Model        | Trials | Pruned | Repeat draws (cached) | Fully evaluated configurations | Of the grid |
| ------------ | ------ | ------ | --------------------- | ------------------------------ | ----------- |
| SVM          | 150    | 55     | 54                    | 41                             | 1.9 %       |
| LogReg       | 150    | 63     | 43                    | 44                             | 4.2 %       |
| BERT         | 40     | 19     | 5                     | 16                             | 2.5 %       |
| DeBERTa      | 40     | 17     | 4                     | 19                             | 3.0 %       |
| Qwen3-4B     | 40     | 18     | 1                     | 21                             | 0.4 %       |
| Llama-3.2-3B | 40     | 13     | 3                     | 24                             | 0.4 %       |

---

## 7. Cost


| Model        | Search (h) | Final fits (h) | Total (h) | Trials | Pruned | Repeat draws |
| ------------ | ---------- | -------------- | --------- | ------ | ------ | ------------ |
| Qwen3-4B     | 148.8      | 2.4            | 151.2     | 400    | 156    | 19           |
| Llama-3.2-3B | 88.4       | 1.6            | 90.0      | 400    | 148    | 28           |
| DeBERTa      | 25.0       | 0.4            | 25.5      | 400    | 130    | 56           |
| BERT         | 14.3       | 0.3            | 14.6      | 400    | 141    | 62           |
| LogReg       | 3.5        | 0.0            | 3.5       | 1500   | 643    | 424          |
| SVM          | 0.1        | 0.0            | 0.1       | 1500   | 669    | 383          |


Summed GPU time 285 h for the nested run, inflated because several jobs shared a card. Pruning
removed 33–45% of trials, at or above the ~33% saving the protocol assumed.

Measured wall clock, from the first training job to the last:


| Phase              | Wall clock | Workers                                                     |
| ------------------ | ---------- | ----------------------------------------------------------- |
| Nested CV          | **74.5 h** | 2 per card (73, 74 h on GPU 0; 66, 67 h on GPU 1) + 3 h CPU |
| Flat 3-fold search | **14.1 h** | 1 per card (12.9 h, 14.1 h)                                 |


---

## 8. Search space

What Optuna searched, per family. Every model of a family uses the identical space in the inner
searches and in the flat search, so the two are comparable by construction. The table and the grid
sizes are generated by `03_results.ipynb` (Appendix Table 2) directly from the search space in
`nested_cv_common.py`, so they cannot drift from the code that ran.

| Parameter | SVM / Logistic regression | BERT / DeBERTa | Qwen3-4B / Llama-3.2-3B |
| --- | --- | --- | --- |
| learning rate | — | 1e-5, 2e-5, 3e-5, 5e-5 | 5.0e-5, 8.9e-5, 1.6e-4, 2.8e-4, 5.0e-4 (log scale, quarter-decade steps) |
| epochs | — | 8, 12, 16, 20, 24 | 2, 6, 10, 14 |
| batch size | — | 16, 32 | 8, 16, 32 |
| scheduler | — | linear, cosine | linear, cosine |
| warmup ratio | — | 0.0, 0.1 | 0.0, 0.1 |
| weight decay | — | 0.01, 0.1 | 0.01, 0.1 |
| class weighting | none, balanced | none, balanced | none, balanced |
| LoRA rank *r* | — | — | 8, 16, 32 (α = 2*r*, dropout 0.05) |
| LoRA target modules | — | — | attn (q, k, v, o), attn+mlp (q, k, v, o, gate, up, down) |
| C | 0.001 … 100 in half-decade steps (11 values) | — | — |
| n-gram range | 1, 1–2, 1–3 | — | — |
| min_df | 1, 2, 3, 5 | — | — |
| sublinear tf | yes, no | — | — |
| stop words | none, english | — | — |
| loss | hinge, squared hinge (SVM only) | — | — |

Resulting grid sizes and what the budget covers of them:

| Model | Grid points | Trials per fold | Nominal coverage |
| --- | --- | --- | --- |
| SVM | 2,112 | 150 | 7.1 % |
| Logistic regression | 1,056 | 150 | 14.2 % |
| BERT-base-cased | 640 | 40 | 6.2 % |
| DeBERTa-v3-base | 640 | 40 | 6.2 % |
| Qwen3-4B | 5,760 | 40 | 0.7 % |
| Llama-3.2-3B-Instruct | 5,760 | 40 | 0.7 % |

Frozen outside the search: max sequence length 128 (0.0 % of the corpus is longer), evaluation batch
size 64, LoRA α = 2*r* and dropout 0.05, bf16 for both LLMs with gradient checkpointing, training
seed 42 for every fit, 10 outer and 3 inner folds, 10 startup trials before pruning begins, and
macro-F1 as the selection objective.

---

## 9. Literature

### Model selection

| Paper | Supports |
| --- | --- |
| Hey, Keim, Koziolek & Tichy, "NoRBERT: Transfer Learning for Requirements Classification", RE 2020 | Pre-trained transformers transfer to requirements classification and beat classical baselines, which is why encoder transformers are in the comparison |
| Kurtanović & Maalej, "Automatically Classifying Functional and Non-functional Requirements Using Supervised Machine Learning", RE 2017 | Supervised classifiers over TF-IDF features as the established baseline for this task, which is why SVM and logistic regression are the classical family |
| He, Gao & Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing", ICLR 2023 (arXiv:2111.09543); architecture in He, Liu, Gao & Chen, "DeBERTa: Decoding-enhanced BERT with Disentangled Attention", ICLR 2021 | The `deberta-v3-base` checkpoint, the stronger encoder of the same size |
| "Qwen3 Technical Report", arXiv:2505.09388, 2025 | The `Qwen3-4B` checkpoint and its intended fine-tuning use |
| Meta AI, "Llama-3.2-3B-Instruct model card", 2024; lineage in Grattafiori et al., "The Llama 3 Herd of Models", arXiv:2407.21783, 2024 | The `Llama-3.2-3B-Instruct` checkpoint. There is no Llama 3.2 paper; the Herd paper covers 3 and 3.1 |

### Hyperparameter selection

| Paper | Supports |
| --- | --- |
| Mosbach, Andriushchenko & Klakow, "On the Stability of Fine-tuning BERT: Misconceptions, Explanations, and Strong Baselines", ICLR 2021 | Small learning rates and longer training stabilise fine-tuning on small datasets, which is why the encoder grid runs 1e-5 to 5e-5 over 8 to 24 epochs |
| Zhang, Wu, Katiyar, Weinberger & Artzi, "Revisiting Few-sample BERT Fine-tuning", ICLR 2021 | Few-sample fine-tuning is sensitive to the optimiser settings and the number of epochs, which is why the schedule, warmup ratio and weight decay are searched rather than fixed |
| Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang & Chen, "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022 | The adapter method and its parameters, which is why rank, α = 2*r* and the target module sets are the LLM dimensions searched |
