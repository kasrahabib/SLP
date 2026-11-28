# Training Classifiers

This directory contains all scripts used to fine-tune the embedding model on PROMISE NFR.

1. **[`creating_train_test_set.ipynb`](./creating_train_test_set.ipynb)** prepares the dataset and splits it into 80% for label propagation and 20% held out for downstream evaluation when fine-tuning embedder models: one for functional vs. non-functional and another for ten non-functional subclass tasks.

2. **[`training_fnf_embedder.ipynb`](./training_fnf_embedder.ipynb)** trains the embedding model on the 80% functional vs. non-functional requirements.

3. **[`nf_subclasses_embedder.ipynb`](./nf_subclasses_embedder.ipynb)** trains the embedding model on the 80% ten non-functional subclasses.
