from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable, Mapping, Protocol, Sequence

import random

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import precision_recall_fscore_support
from sklearn.mixture import GaussianMixture
from sklearn.svm import OneClassSVM
from skimage.filters import (
    threshold_isodata,
    threshold_li,
    threshold_otsu,
    threshold_yen,
)

# custom Gwet's AC1 agreement metrics
from metrics.gwets import gwet_ac1_nominal, bootstrap_gwet_ac1


Label = Hashable


class ClusterModel(Protocol):
    """Interface required from the clustering model."""

    def transform(self, x: ArrayLike) -> NDArray[np.floating]:
        """Return distances from each sample to every cluster center."""
        ...


@dataclass(frozen=True)
class AutoFilterConfig:
    """Configuration for automatic cluster filtering experiments."""

    random_state: int = 42

    otsu_nbins_grid: tuple[int, ...] = (128, 256, 512)
    isodata_nbins_grid: tuple[int, ...] = (32, 64, 128, 256, 512)
    yen_nbins_grid: tuple[int, ...] = (32, 64, 128, 256, 512)

    gmm_min_cluster_n_grid: tuple[int, ...] = (6,)
    gmm_n_components_grid: tuple[int, ...] = (2,)
    gmm_covariance_type_grid: tuple[str, ...] = ("full", "diag", "spherical")
    gmm_reg_covar_grid: tuple[float, ...] = (1e-6, 1e-5, 1e-4)
    gmm_posterior_threshold_grid: tuple[float, ...] = (0.50, 0.60, 0.70)

    ocsvm_kernel_grid: tuple[str, ...] = ("rbf",)
    ocsvm_nu_grid: tuple[float, ...] = (0.05, 0.10, 0.20)
    ocsvm_gamma_grid: tuple[str | float, ...] = ("scale",)

    min_cluster_n: int = 6
    outlier_min_cluster_n: int = 10
    zero_division: int | str = 0

    def __post_init__(self) -> None:
        if self.min_cluster_n < 1:
            raise ValueError("min_cluster_n must be at least 1.")

        if self.outlier_min_cluster_n < 1:
            raise ValueError("outlier_min_cluster_n must be at least 1.")

        _validate_positive_grid("otsu_nbins_grid", self.otsu_nbins_grid)
        _validate_positive_grid("isodata_nbins_grid", self.isodata_nbins_grid)
        _validate_positive_grid("yen_nbins_grid", self.yen_nbins_grid)

        _validate_positive_grid(
            "gmm_min_cluster_n_grid",
            self.gmm_min_cluster_n_grid,
        )

        _validate_positive_grid(
            "gmm_n_components_grid",
            self.gmm_n_components_grid,
        )

        if any(value < 0 for value in self.gmm_reg_covar_grid):
            raise ValueError("All values in gmm_reg_covar_grid must be non-negative.")

        if any(
            value <= 0 or value > 1
            for value in self.gmm_posterior_threshold_grid
        ):
            raise ValueError(
                "All values in gmm_posterior_threshold_grid must be in (0, 1]."
            )

        valid_gmm_covariance_types = {"full", "tied", "diag", "spherical"}
        if any(
            value not in valid_gmm_covariance_types
            for value in self.gmm_covariance_type_grid
        ):
            raise ValueError(
                "gmm_covariance_type_grid values must be one of "
                f"{valid_gmm_covariance_types}."
            )

        valid_ocsvm_kernels = {"linear", "poly", "rbf", "sigmoid"}
        if any(
            value not in valid_ocsvm_kernels
            for value in self.ocsvm_kernel_grid
        ):
            raise ValueError(
                f"ocsvm_kernel_grid values must be one of {valid_ocsvm_kernels}."
            )

        if any(value <= 0 or value >= 1 for value in self.ocsvm_nu_grid):
            raise ValueError(
                "All values in ocsvm_nu_grid must be between 0 and 1."
            )


@dataclass
class AutoFilterResult:
    """All outputs produced by the filter comparison."""

    baseline: pd.DataFrame
    results: pd.DataFrame
    best_by_method: pd.DataFrame
    detailed_outputs: dict[str, pd.DataFrame] = field(default_factory=dict)
    class_counts: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass(frozen=True)
class _DistanceData:
    clusters: NDArray[np.int_]
    nearest: NDArray[np.floating]
    second: NDArray[np.floating]
    margin: NDArray[np.floating]


def compare_auto_filters(
    cluster_model: ClusterModel,
    embeddings: ArrayLike,
    true_labels: Sequence[Label],
    cluster_id_to_label: Mapping[int, Label],
    *,
    texts: Sequence[str] | None = None,
    text_column: str = "RequirementText",
    config: AutoFilterConfig | None = None,
) -> AutoFilterResult:
    """
    Compare automatic confidence-filtering strategies.

    The compared methods are:
    - no cutoff baseline
    - clusterwise Otsu thresholding on centroid distance
    - clusterwise Isodata thresholding on centroid distance
    - clusterwise Li thresholding on centroid distance
    - clusterwise Yen thresholding on centroid distance
    - clusterwise Gaussian Mixture Model filtering on centroid distance
    - clusterwise One-Class SVM filtering
    """
    config = config or AutoFilterConfig()

    _set_reproducibility_seed(config.random_state)

    x = np.asarray(embeddings)
    y_true = np.asarray(true_labels, dtype=object)

    _validate_inputs(
        embeddings=x,
        true_labels=y_true,
        texts=texts,
        cluster_id_to_label=cluster_id_to_label,
    )

    distance_data = _calculate_distance_data(cluster_model, x)

    propagated_labels = _labels_from_clusters(
        distance_data.clusters,
        cluster_id_to_label,
    )

    baseline_rows: list[dict[str, Any]] = []
    experiment_rows: list[dict[str, Any]] = []
    outputs: dict[str, pd.DataFrame] = {}

    def evaluate(
        *,
        method: str,
        keep: NDArray[np.bool_],
        hyperparameters: Mapping[str, Any],
        extra_columns: Mapping[str, ArrayLike] | None = None,
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        return _evaluate_filter(
            method=method,
            keep=keep,
            hyperparameters=hyperparameters,
            distance_data=distance_data,
            true_labels=y_true,
            propagated_labels=propagated_labels,
            cluster_id_to_label=cluster_id_to_label,
            zero_division=config.zero_division,
            texts=texts,
            text_column=text_column,
            extra_columns=extra_columns,
        )

    # Baseline: no filtering
    keep, cutoffs = _no_cutoff_keep(len(distance_data.nearest))

    row, output = evaluate(
        method="baseline_no_cutoff",
        keep=keep,
        hyperparameters=_hyperparameters(
            random_state=config.random_state,
        ),
        extra_columns={"cutoff": cutoffs},
    )

    baseline_rows.append(row)
    outputs["no_cutoff_full_propagation"] = output

    # Otsu
    for nbins in config.otsu_nbins_grid:
        keep_base, base_cutoffs = _clusterwise_threshold_keep(
            values=distance_data.nearest,
            clusters=distance_data.clusters,
            min_cluster_n=config.min_cluster_n,
            threshold_function=threshold_otsu,
            nbins=nbins,
        )

        row, output = evaluate(
            method="otsu",
            keep=keep_base,
            hyperparameters=_hyperparameters(
                random_state=config.random_state,
                base_nbins=nbins,
            ),
            extra_columns={"base_cutoff": base_cutoffs},
        )

        experiment_rows.append(row)
        outputs[f"otsu__nbins_{nbins}"] = output

    # Isodata
    for nbins in config.isodata_nbins_grid:
        keep_base, base_cutoffs = _clusterwise_threshold_keep(
            values=distance_data.nearest,
            clusters=distance_data.clusters,
            min_cluster_n=config.min_cluster_n,
            threshold_function=threshold_isodata,
            nbins=nbins,
        )

        row, output = evaluate(
            method="isodata",
            keep=keep_base,
            hyperparameters=_hyperparameters(
                random_state=config.random_state,
                base_nbins=nbins,
            ),
            extra_columns={"base_cutoff": base_cutoffs},
        )

        experiment_rows.append(row)
        outputs[f"isodata__nbins_{nbins}"] = output

    # Li
    keep_base, base_cutoffs = _clusterwise_threshold_keep(
        values=distance_data.nearest,
        clusters=distance_data.clusters,
        min_cluster_n=config.min_cluster_n,
        threshold_function=threshold_li,
        nbins=None,
    )

    row, output = evaluate(
        method="li",
        keep=keep_base,
        hyperparameters=_hyperparameters(
            random_state=config.random_state,
        ),
        extra_columns={"base_cutoff": base_cutoffs},
    )

    experiment_rows.append(row)
    outputs["li"] = output

    # Yen
    for nbins in config.yen_nbins_grid:
        keep_base, base_cutoffs = _clusterwise_threshold_keep(
            values=distance_data.nearest,
            clusters=distance_data.clusters,
            min_cluster_n=config.min_cluster_n,
            threshold_function=threshold_yen,
            nbins=nbins,
        )

        row, output = evaluate(
            method="yen",
            keep=keep_base,
            hyperparameters=_hyperparameters(
                random_state=config.random_state,
                base_nbins=nbins,
            ),
            extra_columns={"base_cutoff": base_cutoffs},
        )

        experiment_rows.append(row)
        outputs[f"yen__nbins_{nbins}"] = output

    # Gaussian Mixture Model
    for gmm_min_cluster_n in config.gmm_min_cluster_n_grid:
        for n_components in config.gmm_n_components_grid:
            for covariance_type in config.gmm_covariance_type_grid:
                for reg_covar in config.gmm_reg_covar_grid:
                    for posterior_threshold in config.gmm_posterior_threshold_grid:
                        keep_base, base_cutoffs, near_probability = (
                            _clusterwise_gmm_keep(
                                values=distance_data.nearest,
                                clusters=distance_data.clusters,
                                random_state=config.random_state,
                                min_cluster_n=gmm_min_cluster_n,
                                n_components=n_components,
                                covariance_type=covariance_type,
                                reg_covar=reg_covar,
                                posterior_threshold=posterior_threshold,
                            )
                        )

                        row, output = evaluate(
                            method="gmm",
                            keep=keep_base,
                            hyperparameters=_hyperparameters(
                                random_state=config.random_state,
                                gmm_min_cluster_n=gmm_min_cluster_n,
                                gmm_n_components=n_components,
                                gmm_covariance_type=covariance_type,
                                gmm_reg_covar=reg_covar,
                                gmm_posterior_threshold=posterior_threshold,
                            ),
                            extra_columns={
                                "base_cutoff": base_cutoffs,
                                "gmm_near_probability": near_probability,
                            },
                        )

                        experiment_rows.append(row)
                        outputs[
                            (
                                f"gmm__rs_{config.random_state}"
                                f"__minn_{gmm_min_cluster_n}"
                                f"__k_{n_components}"
                                f"__cov_{covariance_type}"
                                f"__reg_{reg_covar}"
                                f"__pth_{posterior_threshold}"
                            )
                        ] = output

    # One-Class SVM
    for kernel in config.ocsvm_kernel_grid:
        for nu in config.ocsvm_nu_grid:
            for gamma in config.ocsvm_gamma_grid:
                keep_base, svm_scores = _clusterwise_oneclass_svm_keep(
                    embeddings=x,
                    clusters=distance_data.clusters,
                    kernel=kernel,
                    nu=nu,
                    gamma=gamma,
                    min_cluster_n=config.outlier_min_cluster_n,
                )

                row, output = evaluate(
                    method="one_class_svm",
                    keep=keep_base,
                    hyperparameters=_hyperparameters(
                        random_state=config.random_state,
                        ocsvm_kernel=kernel,
                        ocsvm_nu=nu,
                        ocsvm_gamma=gamma,
                        outlier_min_cluster_n=config.outlier_min_cluster_n,
                    ),
                    extra_columns={"ocsvm_score": svm_scores},
                )

                experiment_rows.append(row)
                outputs[
                    (
                        f"one_class_svm"
                        f"__kernel_{kernel}"
                        f"__nu_{nu}"
                        f"__gamma_{gamma}"
                        f"__minn_{config.outlier_min_cluster_n}"
                    )
                ] = output

    baseline_df = pd.DataFrame(baseline_rows)
    results_df = _sort_results(pd.DataFrame(experiment_rows))
    best_by_method_df = _get_best_by_method(results_df)
    class_count_df = _build_class_counts(outputs)

    return AutoFilterResult(
        baseline=baseline_df,
        results=results_df,
        best_by_method=best_by_method_df,
        detailed_outputs=outputs,
        class_counts=class_count_df,
    )


def _set_reproducibility_seed(random_state: int) -> None:
    """Set Python and NumPy random seeds for reproducibility."""
    random.seed(random_state)
    np.random.seed(random_state)


def _calculate_distance_data(
    cluster_model: ClusterModel,
    embeddings: NDArray[Any],
) -> _DistanceData:
    distances = np.asarray(cluster_model.transform(embeddings))

    if distances.ndim != 2:
        raise ValueError(
            "cluster_model.transform() must return a two-dimensional array."
        )

    if distances.shape[1] < 2:
        raise ValueError(
            "At least two clusters are required to calculate second-nearest distance."
        )

    clusters = np.argmin(distances, axis=1)
    sorted_distances = np.sort(distances, axis=1)

    nearest = sorted_distances[:, 0]
    second = sorted_distances[:, 1]
    margin = second - nearest

    return _DistanceData(
        clusters=clusters,
        nearest=nearest,
        second=second,
        margin=margin,
    )


def _labels_from_clusters(
    clusters: NDArray[np.int_],
    cluster_id_to_label: Mapping[int, Label],
) -> NDArray[np.object_]:
    try:
        return np.asarray(
            [cluster_id_to_label[int(cluster)] for cluster in clusters],
            dtype=object,
        )
    except KeyError as error:
        missing_cluster = error.args[0]
        raise ValueError(
            f"No propagated label is defined for cluster {missing_cluster}."
        ) from error


def _evaluate_filter(
    *,
    method: str,
    keep: NDArray[np.bool_],
    hyperparameters: Mapping[str, Any],
    distance_data: _DistanceData,
    true_labels: NDArray[np.object_],
    propagated_labels: NDArray[np.object_],
    cluster_id_to_label: Mapping[int, Label],
    zero_division: int | str,
    texts: Sequence[str] | None,
    text_column: str,
    extra_columns: Mapping[str, ArrayLike] | None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    filtered_clusters = distance_data.clusters.copy()
    filtered_clusters[~keep] = -1

    retained = filtered_clusters != -1

    final_labels = np.asarray(
        [
            cluster_id_to_label[int(cluster)]
            if cluster != -1
            else "unknown"
            for cluster in filtered_clusters
        ],
        dtype=object,
    )

    retained_true = true_labels[retained]
    retained_predicted = final_labels[retained]

    metrics = _calculate_metrics(
        retained_true,
        retained_predicted,
        zero_division=zero_division,
    )

    retained_rate = float(retained.mean())

    output = pd.DataFrame(
        {
            "idx": np.arange(len(true_labels)),
            "original_label": true_labels,
            "cluster": distance_data.clusters,
            "cluster_label": propagated_labels,
            "final_label": final_labels,
            "distance": distance_data.nearest,
            "second_distance": distance_data.second,
            "margin": distance_data.margin,
            "retained": retained,
            "correct_before_filter": true_labels == propagated_labels,
            "correct_after_filter": pd.array(
                np.where(retained, true_labels == final_labels, pd.NA),
                dtype="boolean",
            ),
        }
    )

    if texts is not None:
        output.insert(1, text_column, list(texts))

    if extra_columns:
        for column_name, values in extra_columns.items():
            output[column_name] = values

    row: dict[str, Any] = {
        "method": method,
        "total": len(output),
        "retained": int(retained.sum()),
        "cut": int((~retained).sum()),
        "retained_rate": retained_rate,
        "accuracy_retained": metrics["accuracy"],
        "coverage_adjusted_accuracy": (
            retained_rate * metrics["accuracy"]
            if not np.isnan(metrics["accuracy"])
            else np.nan
        ),
        "P": metrics["precision"],
        "R": metrics["recall"],
        "F1": metrics["f1"],
        "ac1": metrics["ac1"],
        "ac1_ci_low": metrics["ac1_ci_low"],
        "ac1_ci_high": metrics["ac1_ci_high"],
        "po": metrics["po"],
        "pe": metrics["pe"],
    }

    row.update(hyperparameters)

    return row, output


def _calculate_metrics(
    true_labels: NDArray[np.object_],
    predicted_labels: NDArray[np.object_],
    *,
    zero_division: int | str,
) -> dict[str, float]:
    if len(true_labels) == 0:
        return {
            "accuracy": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "f1": np.nan,
            "ac1": np.nan,
            "po": np.nan,
            "pe": np.nan,
            "ac1_ci_low": np.nan,
            "ac1_ci_high": np.nan,
        }

    labels = sorted(
        set(true_labels).union(set(predicted_labels)),
        key=str,
    )

    ac1, po, pe = gwet_ac1_nominal(true_labels, predicted_labels, labels=labels)
    _, ac1_ci_low, ac1_ci_high = bootstrap_gwet_ac1(true_labels, predicted_labels, labels=labels)

    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=labels,
        average="weighted",
        zero_division=zero_division,
    )

    return {
        "accuracy": float(np.mean(true_labels == predicted_labels)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "ac1": float(ac1),
        "po": float(po),
        "pe": float(pe),
        "ac1_ci_low": ac1_ci_low,
        "ac1_ci_high": ac1_ci_high,
    }


def _clusterwise_threshold_keep(
    *,
    values: NDArray[np.floating],
    clusters: NDArray[np.int_],
    min_cluster_n: int,
    threshold_function: Any,
    nbins: int | None,
) -> tuple[NDArray[np.bool_], NDArray[np.floating]]:
    keep = np.ones(len(values), dtype=bool)
    cutoffs = np.full(len(values), np.nan)

    for cluster in np.unique(clusters):
        mask = clusters == cluster
        local_values = values[mask]

        if (
            len(local_values) < min_cluster_n
            or np.unique(local_values).size < 2
            or not np.isfinite(local_values).all()
        ):
            local_keep = np.ones(len(local_values), dtype=bool)
            cutoff = np.nan
        else:
            try:
                if nbins is None:
                    cutoff = float(threshold_function(local_values))
                else:
                    cutoff = float(threshold_function(local_values, nbins=nbins))

                local_keep = local_values <= cutoff

            except Exception:
                local_keep = np.ones(len(local_values), dtype=bool)
                cutoff = np.nan

        keep[mask] = local_keep
        cutoffs[mask] = cutoff

    return keep, cutoffs


def _clusterwise_gmm_keep(
    *,
    values: NDArray[np.floating],
    clusters: NDArray[np.int_],
    random_state: int,
    min_cluster_n: int,
    n_components: int = 2,
    covariance_type: str = "full",
    reg_covar: float = 1e-6,
    posterior_threshold: float = 0.50,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.floating],
    NDArray[np.floating],
]:
    keep = np.ones(len(values), dtype=bool)
    near_probability = np.full(len(values), np.nan)
    cutoffs = np.full(len(values), np.nan)

    for cluster in np.unique(clusters):
        mask = clusters == cluster
        local_values_1d = values[mask]
        local_values_2d = local_values_1d.reshape(-1, 1)

        if (
            len(local_values_1d) < min_cluster_n
            or len(local_values_1d) < n_components
            or np.unique(local_values_1d).size < n_components
            or not np.isfinite(local_values_1d).all()
        ):
            local_keep = np.ones(len(local_values_1d), dtype=bool)
            local_probability = np.ones(len(local_values_1d))
            cutoff = np.nan
        else:
            try:
                gmm = GaussianMixture(
                    n_components=n_components,
                    covariance_type=covariance_type,
                    reg_covar=reg_covar,
                    n_init=10,
                    max_iter=500,
                    random_state=random_state,
                )

                components = gmm.fit_predict(local_values_2d)
                probabilities = gmm.predict_proba(local_values_2d)
                means = gmm.means_.ravel()

                near_component = int(np.argmin(means))
                local_probability = probabilities[:, near_component]

                local_keep = (
                    (components == near_component)
                    & (local_probability >= posterior_threshold)
                )

                if n_components == 2:
                    far_component = int(np.argmax(means))
                    cutoff = float(
                        (means[near_component] + means[far_component]) / 2
                    )
                else:
                    sorted_means = np.sort(means)
                    cutoff = float((sorted_means[0] + sorted_means[1]) / 2)

            except Exception:
                local_keep = np.ones(len(local_values_1d), dtype=bool)
                local_probability = np.ones(len(local_values_1d))
                cutoff = np.nan

        keep[mask] = local_keep
        near_probability[mask] = local_probability
        cutoffs[mask] = cutoff

    return keep, cutoffs, near_probability


def _clusterwise_oneclass_svm_keep(
    *,
    embeddings: NDArray[Any],
    clusters: NDArray[np.int_],
    kernel: str,
    nu: float,
    gamma: str | float,
    min_cluster_n: int,
) -> tuple[NDArray[np.bool_], NDArray[np.floating]]:
    keep = np.ones(len(embeddings), dtype=bool)
    scores = np.full(len(embeddings), np.nan)

    for cluster in np.unique(clusters):
        mask = clusters == cluster
        local_x = embeddings[mask]

        if len(local_x) < min_cluster_n:
            local_keep = np.ones(len(local_x), dtype=bool)
            local_scores = np.full(len(local_x), np.nan)
        else:
            try:
                model = OneClassSVM(
                    kernel=kernel,
                    nu=nu,
                    gamma=gamma,
                )

                prediction = model.fit_predict(local_x)

                # +1 = inlier, -1 = outlier.
                local_keep = prediction == 1
                local_scores = model.decision_function(local_x).ravel()

            except Exception:
                local_keep = np.ones(len(local_x), dtype=bool)
                local_scores = np.full(len(local_x), np.nan)

        keep[mask] = local_keep
        scores[mask] = local_scores

    return keep, scores


def _no_cutoff_keep(
    number_of_samples: int,
) -> tuple[NDArray[np.bool_], NDArray[np.floating]]:
    return (
        np.ones(number_of_samples, dtype=bool),
        np.full(number_of_samples, np.nan),
    )


def _hyperparameters(
    *,
    random_state: int | float = np.nan,
    base_nbins: int | float = np.nan,
    gmm_min_cluster_n: int | float = np.nan,
    **extra: Any,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "random_state": random_state,
        "base_nbins": base_nbins,
        "gmm_min_cluster_n": gmm_min_cluster_n,
    }

    params.update(extra)
    return params


def _sort_results(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return results

    return (
        results.sort_values(
            ["ac1", "accuracy_retained", "retained_rate"],
            ascending=False,
        )
        .reset_index(drop=True)
    )


def _get_best_by_method(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return results.copy()

    return (
        results.sort_values(
            [
                "method",
                "ac1",
                "accuracy_retained",
                "retained_rate",
            ],
            ascending=[True, False, False, False],
        )
        .groupby("method", as_index=False)
        .head(1)
        .sort_values(
            ["ac1", "accuracy_retained", "retained_rate"],
            ascending=False,
        )
        .reset_index(drop=True)
    )


def _build_class_counts(
    outputs: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    class_count_frames: list[pd.DataFrame] = []

    for output_key, output in outputs.items():
        counts = (
            output["final_label"]
            .value_counts(dropna=False)
            .rename_axis("label")
            .reset_index(name="count")
        )

        counts["output_key"] = output_key
        counts["rate"] = counts["count"] / len(output)
        class_count_frames.append(counts)

    if not class_count_frames:
        return pd.DataFrame(
            columns=["output_key", "label", "count", "rate"]
        )

    return (
        pd.concat(class_count_frames, ignore_index=True)
        .loc[:, ["output_key", "label", "count", "rate"]]
        .sort_values(
            ["output_key", "count"],
            ascending=[True, False],
        )
        .reset_index(drop=True)
    )


def _validate_inputs(
    *,
    embeddings: NDArray[Any],
    true_labels: NDArray[np.object_],
    texts: Sequence[str] | None,
    cluster_id_to_label: Mapping[int, Label],
) -> None:
    if embeddings.ndim != 2:
        raise ValueError(
            "embeddings must be a two-dimensional array with shape "
            "(n_samples, n_features)."
        )

    if embeddings.shape[0] != len(true_labels):
        raise ValueError(
            "embeddings and true_labels must contain the same number "
            "of samples."
        )

    if texts is not None and len(texts) != len(true_labels):
        raise ValueError(
            "texts and true_labels must contain the same number of samples."
        )

    if not cluster_id_to_label:
        raise ValueError("cluster_id_to_label cannot be empty.")

    if not np.isfinite(embeddings).all():
        raise ValueError("embeddings contain NaN or infinite values.")


def _validate_positive_grid(
    name: str,
    values: Sequence[int],
) -> None:
    if not values:
        raise ValueError(f"{name} cannot be empty.")

    if any(value < 1 for value in values):
        raise ValueError(f"All values in {name} must be positive.")
