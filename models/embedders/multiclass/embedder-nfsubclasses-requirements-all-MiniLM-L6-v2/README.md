---
license: apache-2.0
base_model: sentence-transformers/all-MiniLM-L6-v2
tags:
- generated_from_keras_callback
model-index:
- name: kasrahabib/embedder-nfsubclasses-requirements-all-MiniLM-L6-v2
  results: []
---

<!-- This model card has been generated automatically according to the information Keras had access to. You should
probably proofread and complete it, then remove this comment. -->

# kasrahabib/embedder-nfsubclasses-requirements-all-MiniLM-L6-v2

This model is a fine-tuned version of [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) on an unknown dataset.
It achieves the following results on the evaluation set:
- Train Loss: 0.1956
- Epoch: 19

## Model description

More information needed

## Intended uses & limitations

More information needed

## Training and evaluation data

More information needed

## Training procedure

### Training hyperparameters

The following hyperparameters were used during training:
- optimizer: {'name': 'Adam', 'weight_decay': None, 'clipnorm': None, 'global_clipnorm': None, 'clipvalue': None, 'use_ema': False, 'ema_momentum': 0.99, 'ema_overwrite_frequency': None, 'jit_compile': True, 'is_legacy_optimizer': False, 'learning_rate': {'module': 'keras.optimizers.schedules', 'class_name': 'PolynomialDecay', 'config': {'initial_learning_rate': 2e-05, 'decay_steps': 2580, 'end_learning_rate': 0.0, 'power': 1.0, 'cycle': False, 'name': None}, 'registered_name': None}, 'beta_1': 0.9, 'beta_2': 0.999, 'epsilon': 1e-08, 'amsgrad': False}
- training_precision: float32

### Training results

| Train Loss | Epoch |
|:----------:|:-----:|
| 2.2362     | 0     |
| 1.9956     | 1     |
| 1.6092     | 2     |
| 1.2192     | 3     |
| 0.9210     | 4     |
| 0.7306     | 5     |
| 0.6095     | 6     |
| 0.5126     | 7     |
| 0.4542     | 8     |
| 0.3934     | 9     |
| 0.3442     | 10    |
| 0.3064     | 11    |
| 0.2817     | 12    |
| 0.2583     | 13    |
| 0.2405     | 14    |
| 0.2271     | 15    |
| 0.2149     | 16    |
| 0.2071     | 17    |
| 0.2001     | 18    |
| 0.1956     | 19    |


### Framework versions

- Transformers 4.42.3
- TensorFlow 2.15.0
- Datasets 2.19.1
- Tokenizers 0.19.1
