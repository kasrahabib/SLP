# Semi-Supervised Cross-Domain Semantic Label Propagation for Requirements Classification via Embedding Clustering

This repository provides the ***replication package*** for our paper, **“Semi-Supervised Cross-Domain Semantic Label Propagation for Requirements Classification via Embedding Clustering.”**

We propose Semantic Label Propagation (SLP), a semi-supervised approach for transferring requirement labels from a small, human-labeled source dataset to a large, unlabeled target dataset under domain shift. SLP fine-tunes sentence embeddings, clusters requirements based on semantic similarity, and propagates labels through cluster representatives while preserving source-label fidelity.

> [!WARNING]
> Due to the inclusion of trained models from RQ1–RQ3, the repository size exceeds 2 GB. Downloading the repository via GitHub's **Download ZIP** option may result in a timeout. If this occurs, please use Git LFS:
>
> ```bash
> git lfs install
> git clone https://github.com/kasrahabib/SLP.git
> cd SLP
> git lfs pull
> ```
>
> This workaround is intended for the peer-review phase. A stable ZIP archive of the replication package will be made available on Zenodo upon publication.

## Repository Structure

<pre>
<b>SLP/</b>
├── <b>datasets/</b>
├── <b>evaluation/</b>
│   ├── appendices/
│   ├── environment/
│   ├── RQ1/
│   ├── RQ2/
│   ├── RQ3/
│   ├── RQ4/
│   └── src/
└── <b>models/</b>
    ├── classifiers/
    ├── clusterer/
    └── embedders/
</pre>


## Repository Organization

The repository is organized into three main components:

1. **[`datasets/`](./datasets/)**: contains all experimental data used in our study, including PROMISE (source dataset), SwaRD (target dataset), evaluation samples, automated baseline predictions, participant annotations, and adjudicated labels. During peer review, these data are distributed separately through the private link provided in the Data Availability section (Section IX) of the submitted manuscript. See [`datasets/README.md`](./datasets/README.md) for download and setup instructions.

2. **[`evaluation/`](./evaluation/)**: contains the evaluation notebooks, supporting materials, implementation code, appendices, and environment configuration required to reproduce the results of each research question (RQ1–RQ4).

3. **[`models/`](./models/)**: contains all trained models used in the study, except those trained during nested and flat cross-validation in RQ4. See [`models/README.md`](./models/README.md) for further details on model availability and reproducibility.

Further details and replication instructions are provided in the corresponding directory-level README files.

## 🔒 Copyright, License, and Availability

**Copyright © 2026 SLP Authors. All rights reserved for the authors' original contributions.**

**During peer review:** This repository is made publicly accessible to facilitate peer review and replication. We ask readers to refrain from further redistribution or dissemination of the authors' original contributions without prior authorization during the review period.

**Post-publication:** The replication package will be archived on Zenodo and released under an open license, subject to applicable third-party licensing and redistribution restrictions.

Third-party datasets, models, and other resources remain subject to their respective licenses and copyright terms.