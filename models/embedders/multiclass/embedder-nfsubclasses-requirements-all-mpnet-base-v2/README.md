---
license: apache-2.0
base_model: sentence-transformers/all-mpnet-base-v2
tags:
- generated_from_keras_callback
model-index:
- name: kasrahabib/embedder-nfsubclasses-requirements-all-mpnet-base-v2
  results: []
---

<!-- This model card has been generated automatically according to the information Keras had access to. You should
probably proofread and complete it, then remove this comment. -->

# kasrahabib/embedder-nfsubclasses-requirements-all-mpnet-base-v2

This model is a fine-tuned version of [sentence-transformers/all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) on an unknown dataset.
It achieves the following results on the evaluation set:
- Train Loss: 0.0980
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
| 2.1827     | 0     |
| 1.7645     | 1     |
| 1.3039     | 2     |
| 0.9497     | 3     |
| 0.6803     | 4     |
| 0.5213     | 5     |
| 0.4138     | 6     |
| 0.3224     | 7     |
| 0.2786     | 8     |
| 0.2389     | 9     |
| 0.1901     | 10    |
| 0.1659     | 11    |
| 0.1473     | 12    |
| 0.1328     | 13    |
| 0.1229     | 14    |
| 0.1127     | 15    |
| 0.1064     | 16    |
| 0.1014     | 17    |
| 0.0980     | 18    |
| 0.0980     | 19    |


### Framework versions

- Transformers 4.42.3
- TensorFlow 2.15.0
- Datasets 2.19.1
- Tokenizers 0.19.1
