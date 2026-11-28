# Evaluation

This directory contains the main experimental notebooks, results, and supporting materials used to evaluate Semantic Label Propagation (SLP) across the four research questions (RQ1–RQ4).

Each RQ directory contains a main analysis notebook (`RQx_main_analysis.ipynb`) and a `supporting_materials/` directory containing additional experiments, implementations, visualizations, and analyses.

## Directory Organization

1. **[`appendices/`](./appendices/)**: contains supplementary analyses, figures, and results referenced in the manuscript.

2. **[`environment/`](./environment/)**: contains environment specifications and dependencies required to reproduce the experiments.

3. **[`RQ1/`](./RQ1/)**: evaluates embedding clustering and label propagation quality.

4. **[`RQ2/`](./RQ2/)**: evaluates confidence-based filtering of propagated labels.

5. **[`RQ3/`](./RQ3/)**: evaluates SLP against human annotations and automated baselines.

6. **[`RQ4/`](./RQ4/)**: evaluates downstream classifier performance using nested cross-validation. This directory also includes a comprehensive README documenting additional experimental results and analyses not reported in the manuscript or online appendix. Interested readers are encouraged to consult the [`RQ4 README`](./RQ4/README.md) for further insights.

7. **[`src/`](./src/)**: contains reusable implementations for label propagation, evaluation metrics, and confidence-threshold analysis.

## Replication Instructions

Before running the experimental notebooks, ensure that the datasets have been obtained as described in [`datasets/README.md`](../datasets/README.md) and that the execution environment has been configured according to the specifications in [`environment/`](./environment/).

Detailed replication instructions and descriptions of the supporting materials are provided in the respective RQ-level README files.