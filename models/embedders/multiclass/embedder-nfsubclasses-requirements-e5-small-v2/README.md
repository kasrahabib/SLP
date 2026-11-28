---
license: mit
base_model: intfloat/e5-small-v2
tags:
- generated_from_keras_callback
model-index:
- name: kasrahabib/embedder-nfsubclasses-requirements-e5-small-v2
  results: []
---

<!-- This model card has been generated automatically according to the information Keras had access to. You should
probably proofread and complete it, then remove this comment. -->

# kasrahabib/embedder-nfsubclasses-requirements-e5-small-v2

This model is a fine-tuned version of [intfloat/e5-small-v2](https://huggingface.co/intfloat/e5-small-v2) on an unknown dataset.
It achieves the following results on the evaluation set:
- Train Loss: 0.3254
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
| 2.2354     | 0     |
| 2.0501     | 1     |
| 1.7710     | 2     |
| 1.4281     | 3     |
| 1.1408     | 4     |
| 0.9463     | 5     |
| 0.7937     | 6     |
| 0.6936     | 7     |
| 0.6087     | 8     |
| 0.5522     | 9     |
| 0.4971     | 10    |
| 0.4566     | 11    |
| 0.4269     | 12    |
| 0.3963     | 13    |
| 0.3781     | 14    |
| 0.3596     | 15    |
| 0.3466     | 16    |
| 0.3357     | 17    |
| 0.3293     | 18    |
| 0.3254     | 19    |


### Framework versions

- Transformers 4.42.3
- TensorFlow 2.15.0
- Datasets 2.19.1
- Tokenizers 0.19.1
