from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Hashable, Mapping, Protocol

import random
import time

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.mixture import GaussianMixture
from sklearn.svm import OneClassSVM
from skimage.filters import (
    threshold_isodata,
    threshold_li,
    threshold_otsu,
    threshold_yen,
)


Label = Hashable


class ClusterModel(Protocol):
    """
    Configuration for label propagation and automatic confidence filtering.

    This configuration controls how labels are propagated from a fitted PROMISE
    cluster model to a target dataset such as SwaRD. The selected method and
    hyperparameters should match the best configuration selected on the held-out
    PROMISE-20 validation split.

    Parameters
    ----------
    method:
        Filtering method to apply. Supported values are:

        - FilterMethod.NO_CUTOFF:
          Propagate every nearest-centroid label with no filtering.

        - FilterMethod.OTSU:
          Apply clusterwise Otsu thresholding to nearest-centroid distances.
          Requires ``base_nbins`` and ``min_cluster_n``.

        - FilterMethod.ISODATA:
          Apply clusterwise Isodata thresholding to nearest-centroid distances.
          Requires ``base_nbins`` and ``min_cluster_n``.

        - FilterMethod.LI:
          Apply clusterwise Li thresholding to nearest-centroid distances.
          Requires ``min_cluster_n``. ``base_nbins`` is not used.

        - FilterMethod.YEN:
          Apply clusterwise Yen thresholding to nearest-centroid distances.
          Requires ``base_nbins`` and ``min_cluster_n``.

        - FilterMethod.GMM:
          Apply clusterwise Gaussian Mixture Model filtering to nearest-centroid
          distances. Each cluster is modeled using ``gmm_n_components`` mixture
          components. The lowest-mean component is treated as the near-centroid
          / confident component. Samples are retained only if they are assigned
          to that component and their posterior probability is at least
          ``gmm_posterior_threshold``. Requires ``random_state``,
          ``gmm_min_cluster_n``, ``gmm_n_components``,
          ``gmm_covariance_type``, ``gmm_reg_covar``, and
          ``gmm_posterior_threshold``.

        - FilterMethod.ONE_CLASS_SVM:
          Apply clusterwise One-Class SVM filtering to target embeddings.
          Requires ``ocsvm_kernel``, ``ocsvm_nu``, ``ocsvm_gamma``, and
          ``outlier_min_cluster_n``.

    random_state:
        Single reproducibility seed used by stochastic components. This is
        especially important for GMM. Use the same value as in
        ``AutoFilterConfig`` during PROMISE-20 filter selection.

    base_nbins:
        Number of histogram bins used by histogram-based thresholding methods.
        Used by Otsu, Isodata, and Yen. Not used by Li, GMM, One-Class SVM,
        or no-cutoff propagation.

    min_cluster_n:
        Minimum number of target samples assigned to a cluster before applying
        clusterwise distance thresholding. Used by Otsu, Isodata, Li, and Yen.

    gmm_min_cluster_n:
        Minimum number of target samples assigned to a cluster before fitting
        a GMM inside that cluster. Used only by GMM.

    gmm_n_components:
        Number of mixture components used by the clusterwise GMM. The default
        is 2, corresponding to near-centroid/confident and far-from-centroid/
        uncertain distance components. Used only by GMM.

    gmm_covariance_type:
        Covariance parameterization used by sklearn's GaussianMixture. Supported
        values are ``"full"``, ``"tied"``, ``"diag"``, and ``"spherical"``.
        Used only by GMM.

    gmm_reg_covar:
        Non-negative regularization added to the diagonal of the GMM covariance
        matrix for numerical stability. Used only by GMM.

    gmm_posterior_threshold:
        Minimum posterior probability required for a sample to be retained as
        part of the near-centroid/confident GMM component. Used only by GMM.

    ocsvm_kernel:
        Kernel used by the clusterwise One-Class SVM. Commonly ``"rbf"``.
        Used only by One-Class SVM.

    ocsvm_nu:
        Expected outlier proportion for One-Class SVM. Must be between 0 and 1.
        Used only by One-Class SVM.

    ocsvm_gamma:
        Kernel coefficient for One-Class SVM. Common values are ``"scale"`` and
        ``"auto"``. Used only by One-Class SVM.

    outlier_min_cluster_n:
        Minimum number of target samples assigned to a cluster before fitting
        One-Class SVM inside that cluster. Used only by One-Class SVM.

    unknown_label:
        Label assigned to rejected samples.

    Examples
    --------
    Otsu propagation:

    >>> config = PropagationConfig(
    ...     method=FilterMethod.OTSU,
    ...     random_state=42,
    ...     base_nbins=256,
    ...     min_cluster_n=10,
    ...     unknown_label="unknown",
    ... )

    Isodata propagation:

    >>> config = PropagationConfig(
    ...     method=FilterMethod.ISODATA,
    ...     random_state=42,
    ...     base_nbins=256,
    ...     min_cluster_n=10,
    ...     unknown_label="unknown",
    ... )

    Li propagation:

    >>> config = PropagationConfig(
    ...     method=FilterMethod.LI,
    ...     random_state=42,
    ...     min_cluster_n=10,
    ...     unknown_label="unknown",
    ... )

    Yen propagation:

    >>> config = PropagationConfig(
    ...     method=FilterMethod.YEN,
    ...     random_state=42,
    ...     base_nbins=256,
    ...     min_cluster_n=10,
    ...     unknown_label="unknown",
    ... )

    GMM propagation:

    >>> config = PropagationConfig(
    ...     method=FilterMethod.GMM,
    ...     random_state=42,
    ...     gmm_min_cluster_n=10,
    ...     gmm_n_components=2,
    ...     gmm_covariance_type="diag",
    ...     gmm_reg_covar=1e-5,
    ...     gmm_posterior_threshold=0.60,
    ...     unknown_label="unknown",
    ... )

    One-Class SVM propagation:

    >>> config = PropagationConfig(
    ...     method=FilterMethod.ONE_CLASS_SVM,
    ...     random_state=42,
    ...     ocsvm_kernel="rbf",
    ...     ocsvm_nu=0.10,
    ...     ocsvm_gamma="scale",
    ...     outlier_min_cluster_n=10,
    ...     unknown_label="unknown",
    ... )

    No-cutoff propagation:

    >>> config = PropagationConfig(
    ...     method=FilterMethod.NO_CUTOFF,
    ...     random_state=42,
    ...     unknown_label="unknown",
    ... )
    """

    def transform(self, x: ArrayLike) -> NDArray[np.floating]:
        ...


class FilterMethod(str, Enum):
    """Supported label-propagation filtering methods."""

    NO_CUTOFF = "no_cutoff"
    OTSU = "otsu"
    ISODATA = "isodata"
    LI = "li"
    YEN = "yen"
    GMM = "gmm"
    ONE_CLASS_SVM = "one_class_svm"


@dataclass(frozen=True)
class PropagationConfig:
    """
    Configuration for label propagation and automatic confidence filtering.

    The selected method and parameters should match the best configuration
    selected on the held-out PROMISE-20 validation split.
    """

    method: FilterMethod | str = FilterMethod.OTSU
    random_state: int = 42

    # Histogram thresholding: Otsu, Isodata, Yen
    base_nbins: int = 512
    min_cluster_n: int = 6

    # Clusterwise GMM
    gmm_min_cluster_n: int = 6
    gmm_n_components: int = 2
    gmm_covariance_type: str = "full"
    gmm_reg_covar: float = 1e-6
    gmm_posterior_threshold: float = 0.50

    # Clusterwise One-Class SVM
    ocsvm_kernel: str = "rbf"
    ocsvm_nu: float = 0.10
    ocsvm_gamma: str | float = "scale"
    outlier_min_cluster_n: int = 10

    unknown_label: Label = "unknown"

    def __post_init__(self) -> None:
        normalized_method = _normalize_filter_method(self.method)
        object.__setattr__(self, "method", normalized_method)

        if self.base_nbins < 1:
            raise ValueError("base_nbins must be at least 1.")

        if self.min_cluster_n < 1:
            raise ValueError("min_cluster_n must be at least 1.")

        if self.gmm_min_cluster_n < 1:
            raise ValueError("gmm_min_cluster_n must be at least 1.")

        if self.gmm_n_components < 1:
            raise ValueError("gmm_n_components must be at least 1.")

        if self.gmm_reg_covar < 0:
            raise ValueError("gmm_reg_covar must be non-negative.")

        if not 0 < self.gmm_posterior_threshold <= 1:
            raise ValueError("gmm_posterior_threshold must be in (0, 1].")

        valid_gmm_covariance_types = {"full", "tied", "diag", "spherical"}
        if self.gmm_covariance_type not in valid_gmm_covariance_types:
            raise ValueError(
                "gmm_covariance_type must be one of "
                f"{valid_gmm_covariance_types}."
            )

        valid_ocsvm_kernels = {"linear", "poly", "rbf", "sigmoid"}
        if self.ocsvm_kernel not in valid_ocsvm_kernels:
            raise ValueError(
                f"ocsvm_kernel must be one of {valid_ocsvm_kernels}."
            )

        if self.ocsvm_nu <= 0 or self.ocsvm_nu >= 1:
            raise ValueError("ocsvm_nu must be between 0 and 1.")

        if self.outlier_min_cluster_n < 1:
            raise ValueError("outlier_min_cluster_n must be at least 1.")


@dataclass
class PropagationResult:
    """Tables produced by label propagation."""

    samples: pd.DataFrame
    summary: pd.DataFrame
    label_counts: pd.DataFrame


@dataclass(frozen=True)
class _DistanceData:
    """Internal distance-related values calculated for every sample."""

    clusters: NDArray[np.int_]
    nearest: NDArray[np.floating]
    second: NDArray[np.floating]
    margin: NDArray[np.floating]


@dataclass(frozen=True)
class _FilterOutput:
    """Internal output produced by one filtering method."""

    keep: NDArray[np.bool_]
    base_cutoffs: NDArray[np.floating]
    gmm_near_probability: NDArray[np.floating]
    ocsvm_score: NDArray[np.floating]
    processing_time: NDArray[np.floating]


def propagate_labels(
    cluster_model: ClusterModel,
    embeddings: ArrayLike,
    cluster_id_to_label: Mapping[int, Label],
    *,
    metadata: Any | None = None,
    config: PropagationConfig | None = None,
    embedding_times: ArrayLike | None = None,
    normalization_times: ArrayLike | None = None,
) -> PropagationResult:
    """
    Propagate cluster labels to a new dataset.

    Samples rejected by the configured filtering strategy receive the configured
    unknown label. ``embedding_times`` and ``normalization_times`` are optional
    per-sample costs measured before this function. When supplied, the returned
    sample table contains those costs together with allocated K-means and
    filtering costs and their row-wise sum in ``SLP_time``.
    """
    propagation_start = time.perf_counter()
    config = config or PropagationConfig()

    _set_reproducibility_seed(config.random_state)

    embeddings_array = np.asarray(embeddings)

    _validate_inputs(
        embeddings=embeddings_array,
        cluster_id_to_label=cluster_id_to_label,
    )

    kmeans_start = time.perf_counter()
    distance_data = _calculate_distance_data(
        cluster_model=cluster_model,
        embeddings=embeddings_array,
    )
    kmeans_elapsed = time.perf_counter() - kmeans_start

    original_cluster_labels = _labels_from_clusters(
        clusters=distance_data.clusters,
        cluster_id_to_label=cluster_id_to_label,
    )

    filter_output = _apply_filter_method(
        method=config.method,
        distance_data=distance_data,
        embeddings=embeddings_array,
        random_state=config.random_state,
        base_nbins=config.base_nbins,
        min_cluster_n=config.min_cluster_n,
        gmm_min_cluster_n=config.gmm_min_cluster_n,
        gmm_n_components=config.gmm_n_components,
        gmm_covariance_type=config.gmm_covariance_type,
        gmm_reg_covar=config.gmm_reg_covar,
        gmm_posterior_threshold=config.gmm_posterior_threshold,
        ocsvm_kernel=config.ocsvm_kernel,
        ocsvm_nu=config.ocsvm_nu,
        ocsvm_gamma=config.ocsvm_gamma,
        outlier_min_cluster_n=config.outlier_min_cluster_n,
    )

    final_clusters = distance_data.clusters.copy()
    final_clusters[~filter_output.keep] = -1

    final_labels = _labels_from_filtered_clusters(
        clusters=final_clusters,
        cluster_id_to_label=cluster_id_to_label,
        unknown_label=config.unknown_label,
    )

    number_of_samples = len(embeddings_array)
    embedding_time = _normalize_timing_values(
        name="embedding_times",
        values=embedding_times,
        expected_length=number_of_samples,
    )
    normalization_time = _normalize_timing_values(
        name="normalization_times",
        values=normalization_times,
        expected_length=number_of_samples,
    )
    kmeans_time = np.full(
        number_of_samples,
        kmeans_elapsed / number_of_samples,
    )

    samples = pd.DataFrame(
        {
            "idx": np.arange(len(embeddings_array)),
            "cluster": distance_data.clusters,
            "cluster_label": original_cluster_labels,
            "final_cluster": final_clusters,
            "final_label": final_labels,
            "distance": distance_data.nearest,
            "second_distance": distance_data.second,
            "margin": distance_data.margin,
            "retained": filter_output.keep,
            "base_cutoff": filter_output.base_cutoffs,
            "gmm_near_probability": filter_output.gmm_near_probability,
            "ocsvm_score": filter_output.ocsvm_score,
        }
    )

    metadata_df = _normalize_metadata(
        metadata=metadata,
        expected_length=len(samples),
    )

    if metadata_df is not None:
        duplicate_columns = set(metadata_df.columns).intersection(samples.columns)

        if duplicate_columns:
            duplicates = ", ".join(sorted(duplicate_columns))
            raise ValueError(
                "Metadata contains column names reserved by the propagation "
                f"output: {duplicates}."
            )

        samples = pd.concat(
            [metadata_df, samples],
            axis=1,
        )

    summary = _build_summary(
        config=config,
        keep=filter_output.keep,
    )

    label_counts = _build_label_counts(
        final_labels=final_labels,
    )

    measured_filter_time = float(filter_output.processing_time.sum())
    measured_propagation_time = time.perf_counter() - propagation_start
    shared_propagation_time = max(
        0.0,
        measured_propagation_time
        - kmeans_elapsed
        - measured_filter_time,
    )
    propagation_time = (
        filter_output.processing_time
        + shared_propagation_time / number_of_samples
    )

    samples["embedding_time"] = embedding_time
    samples["normalization_time"] = normalization_time
    samples["kmeans_time"] = kmeans_time
    samples["propagation_time"] = propagation_time
    samples["SLP_time"] = (
        embedding_time
        + normalization_time
        + kmeans_time
        + propagation_time
    )

    return PropagationResult(
        samples=samples,
        summary=summary,
        label_counts=label_counts,
    )


def _set_reproducibility_seed(random_state: int) -> None:
    random.seed(random_state)
    np.random.seed(random_state)


def _calculate_distance_data(
    *,
    cluster_model: ClusterModel,
    embeddings: NDArray[Any],
) -> _DistanceData:
    distances = np.asarray(cluster_model.transform(embeddings))

    if distances.ndim != 2:
        raise ValueError(
            "cluster_model.transform() must return a two-dimensional array."
        )

    if distances.shape[0] != len(embeddings):
        raise ValueError(
            "cluster_model.transform() returned a different number of rows "
            "than the supplied embeddings."
        )

    if distances.shape[1] < 2:
        raise ValueError(
            "At least two clusters are required to calculate second-nearest "
            "distance and distance margin."
        )

    if not np.isfinite(distances).all():
        raise ValueError(
            "cluster_model.transform() returned NaN or infinite distances."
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


def _apply_filter_method(
    *,
    method: FilterMethod,
    distance_data: _DistanceData,
    embeddings: NDArray[Any],
    random_state: int,
    base_nbins: int,
    min_cluster_n: int,
    gmm_min_cluster_n: int,
    gmm_n_components: int,
    gmm_covariance_type: str,
    gmm_reg_covar: float,
    gmm_posterior_threshold: float,
    ocsvm_kernel: str,
    ocsvm_nu: float,
    ocsvm_gamma: str | float,
    outlier_min_cluster_n: int,
) -> _FilterOutput:
    number_of_samples = len(distance_data.nearest)
    empty_values = np.full(number_of_samples, np.nan)

    if method is FilterMethod.NO_CUTOFF:
        return _FilterOutput(
            keep=np.ones(number_of_samples, dtype=bool),
            base_cutoffs=empty_values.copy(),
            gmm_near_probability=empty_values.copy(),
            ocsvm_score=empty_values.copy(),
            processing_time=np.zeros(number_of_samples),
        )

    if method is FilterMethod.OTSU:
        keep, base_cutoffs, processing_time = _clusterwise_threshold_keep(
            values=distance_data.nearest,
            clusters=distance_data.clusters,
            min_cluster_n=min_cluster_n,
            threshold_function=threshold_otsu,
            nbins=base_nbins,
        )

        return _FilterOutput(
            keep=keep,
            base_cutoffs=base_cutoffs,
            gmm_near_probability=empty_values.copy(),
            ocsvm_score=empty_values.copy(),
            processing_time=processing_time,
        )

    if method is FilterMethod.ISODATA:
        keep, base_cutoffs, processing_time = _clusterwise_threshold_keep(
            values=distance_data.nearest,
            clusters=distance_data.clusters,
            min_cluster_n=min_cluster_n,
            threshold_function=threshold_isodata,
            nbins=base_nbins,
        )

        return _FilterOutput(
            keep=keep,
            base_cutoffs=base_cutoffs,
            gmm_near_probability=empty_values.copy(),
            ocsvm_score=empty_values.copy(),
            processing_time=processing_time,
        )

    if method is FilterMethod.LI:
        keep, base_cutoffs, processing_time = _clusterwise_threshold_keep(
            values=distance_data.nearest,
            clusters=distance_data.clusters,
            min_cluster_n=min_cluster_n,
            threshold_function=threshold_li,
            nbins=None,
        )

        return _FilterOutput(
            keep=keep,
            base_cutoffs=base_cutoffs,
            gmm_near_probability=empty_values.copy(),
            ocsvm_score=empty_values.copy(),
            processing_time=processing_time,
        )

    if method is FilterMethod.YEN:
        keep, base_cutoffs, processing_time = _clusterwise_threshold_keep(
            values=distance_data.nearest,
            clusters=distance_data.clusters,
            min_cluster_n=min_cluster_n,
            threshold_function=threshold_yen,
            nbins=base_nbins,
        )

        return _FilterOutput(
            keep=keep,
            base_cutoffs=base_cutoffs,
            gmm_near_probability=empty_values.copy(),
            ocsvm_score=empty_values.copy(),
            processing_time=processing_time,
        )

    if method is FilterMethod.GMM:
        (
            keep,
            base_cutoffs,
            gmm_near_probability,
            processing_time,
        ) = _clusterwise_gmm_keep(
            values=distance_data.nearest,
            clusters=distance_data.clusters,
            random_state=random_state,
            min_cluster_n=gmm_min_cluster_n,
            n_components=gmm_n_components,
            covariance_type=gmm_covariance_type,
            reg_covar=gmm_reg_covar,
            posterior_threshold=gmm_posterior_threshold,
        )

        return _FilterOutput(
            keep=keep,
            base_cutoffs=base_cutoffs,
            gmm_near_probability=gmm_near_probability,
            ocsvm_score=empty_values.copy(),
            processing_time=processing_time,
        )

    if method is FilterMethod.ONE_CLASS_SVM:
        keep, ocsvm_score, processing_time = _clusterwise_oneclass_svm_keep(
            embeddings=embeddings,
            clusters=distance_data.clusters,
            kernel=ocsvm_kernel,
            nu=ocsvm_nu,
            gamma=ocsvm_gamma,
            min_cluster_n=outlier_min_cluster_n,
        )

        return _FilterOutput(
            keep=keep,
            base_cutoffs=empty_values.copy(),
            gmm_near_probability=empty_values.copy(),
            ocsvm_score=ocsvm_score,
            processing_time=processing_time,
        )

    raise ValueError(f"Unsupported filter method: {method!r}")


def _clusterwise_threshold_keep(
    *,
    values: NDArray[np.floating],
    clusters: NDArray[np.int_],
    min_cluster_n: int,
    threshold_function: Any,
    nbins: int | None,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.floating],
    NDArray[np.floating],
]:
    keep = np.ones(len(values), dtype=bool)
    cutoffs = np.full(len(values), np.nan)
    processing_time = np.zeros(len(values))

    for cluster_id in np.unique(clusters):
        cluster_start = time.perf_counter()
        mask = clusters == cluster_id
        cluster_values = values[mask]

        if (
            len(cluster_values) < min_cluster_n
            or np.unique(cluster_values).size < 2
            or not np.isfinite(cluster_values).all()
        ):
            local_keep = np.ones(len(cluster_values), dtype=bool)
            cutoff = np.nan
        else:
            try:
                if nbins is None:
                    cutoff = float(threshold_function(cluster_values))
                else:
                    cutoff = float(
                        threshold_function(
                            cluster_values,
                            nbins=nbins,
                        )
                    )

                local_keep = cluster_values <= cutoff

            except Exception:
                local_keep = np.ones(len(cluster_values), dtype=bool)
                cutoff = np.nan

        keep[mask] = local_keep
        cutoffs[mask] = cutoff
        cluster_elapsed = time.perf_counter() - cluster_start
        processing_time[mask] = cluster_elapsed / len(cluster_values)

    return keep, cutoffs, processing_time


def _clusterwise_gmm_keep(
    *,
    values: NDArray[np.floating],
    clusters: NDArray[np.int_],
    random_state: int,
    min_cluster_n: int,
    n_components: int,
    covariance_type: str,
    reg_covar: float,
    posterior_threshold: float,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.floating],
    NDArray[np.floating],
    NDArray[np.floating],
]:
    keep = np.ones(len(values), dtype=bool)
    cutoffs = np.full(len(values), np.nan)
    near_probability = np.full(len(values), np.nan)
    processing_time = np.zeros(len(values))

    for cluster_id in np.unique(clusters):
        cluster_start = time.perf_counter()
        mask = clusters == cluster_id
        cluster_values_1d = values[mask]
        cluster_values_2d = cluster_values_1d.reshape(-1, 1)

        if (
            len(cluster_values_1d) < min_cluster_n
            or len(cluster_values_1d) < n_components
            or np.unique(cluster_values_1d).size < n_components
            or not np.isfinite(cluster_values_1d).all()
        ):
            local_keep = np.ones(len(cluster_values_1d), dtype=bool)
            local_probability = np.ones(len(cluster_values_1d))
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

                components = gmm.fit_predict(cluster_values_2d)
                probabilities = gmm.predict_proba(cluster_values_2d)
                means = gmm.means_.ravel()

                near_component = int(np.argmin(means))
                local_probability = probabilities[:, near_component]

                local_keep = (
                    (components == near_component)
                    & (local_probability >= posterior_threshold)
                )

                sorted_means = np.sort(means)

                if len(sorted_means) >= 2:
                    cutoff = float(
                        (sorted_means[0] + sorted_means[1]) / 2.0
                    )
                else:
                    cutoff = np.nan

            except Exception:
                local_keep = np.ones(len(cluster_values_1d), dtype=bool)
                local_probability = np.ones(len(cluster_values_1d))
                cutoff = np.nan

        keep[mask] = local_keep
        cutoffs[mask] = cutoff
        near_probability[mask] = local_probability
        cluster_elapsed = time.perf_counter() - cluster_start
        processing_time[mask] = cluster_elapsed / len(cluster_values_1d)

    return keep, cutoffs, near_probability, processing_time


def _clusterwise_oneclass_svm_keep(
    *,
    embeddings: NDArray[Any],
    clusters: NDArray[np.int_],
    kernel: str,
    nu: float,
    gamma: str | float,
    min_cluster_n: int,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.floating],
    NDArray[np.floating],
]:
    keep = np.ones(len(embeddings), dtype=bool)
    scores = np.full(len(embeddings), np.nan)
    processing_time = np.zeros(len(embeddings))

    for cluster_id in np.unique(clusters):
        cluster_start = time.perf_counter()
        mask = clusters == cluster_id
        cluster_embeddings = embeddings[mask]

        if len(cluster_embeddings) < min_cluster_n:
            local_keep = np.ones(len(cluster_embeddings), dtype=bool)
            local_scores = np.full(len(cluster_embeddings), np.nan)
        else:
            try:
                model = OneClassSVM(
                    kernel=kernel,
                    nu=nu,
                    gamma=gamma,
                )

                prediction = model.fit_predict(cluster_embeddings)

                local_keep = prediction == 1
                local_scores = model.decision_function(
                    cluster_embeddings
                ).ravel()

            except Exception:
                local_keep = np.ones(len(cluster_embeddings), dtype=bool)
                local_scores = np.full(len(cluster_embeddings), np.nan)

        keep[mask] = local_keep
        scores[mask] = local_scores
        cluster_elapsed = time.perf_counter() - cluster_start
        processing_time[mask] = cluster_elapsed / len(cluster_embeddings)

    return keep, scores, processing_time


def _labels_from_clusters(
    *,
    clusters: NDArray[np.int_],
    cluster_id_to_label: Mapping[int, Label],
) -> NDArray[np.object_]:
    labels: list[Label] = []

    for cluster in clusters:
        cluster_id = int(cluster)

        try:
            labels.append(cluster_id_to_label[cluster_id])
        except KeyError as error:
            raise ValueError(
                f"No label is defined for cluster {cluster_id}."
            ) from error

    return np.asarray(labels, dtype=object)


def _labels_from_filtered_clusters(
    *,
    clusters: NDArray[np.int_],
    cluster_id_to_label: Mapping[int, Label],
    unknown_label: Label,
) -> NDArray[np.object_]:
    labels: list[Label] = []

    for cluster in clusters:
        cluster_id = int(cluster)

        if cluster_id == -1:
            labels.append(unknown_label)
            continue

        try:
            labels.append(cluster_id_to_label[cluster_id])
        except KeyError as error:
            raise ValueError(
                f"No label is defined for cluster {cluster_id}."
            ) from error

    return np.asarray(labels, dtype=object)


def _normalize_filter_method(
    method: FilterMethod | str,
) -> FilterMethod:
    if isinstance(method, FilterMethod):
        return method

    if not isinstance(method, str):
        raise TypeError(
            "method must be a FilterMethod or string."
        )

    normalized_method = method.strip().lower()

    try:
        return FilterMethod(normalized_method)
    except ValueError as error:
        valid_methods = ", ".join(
            repr(item.value)
            for item in FilterMethod
        )

        raise ValueError(
            f"Unknown filter method {method!r}. "
            f"Expected one of: {valid_methods}."
        ) from error


def _normalize_metadata(
    *,
    metadata: Any | None,
    expected_length: int,
) -> pd.DataFrame | None:
    if metadata is None:
        return None

    if isinstance(metadata, pd.DataFrame):
        metadata_df = metadata.copy()
    elif hasattr(metadata, "to_pandas"):
        metadata_df = metadata.to_pandas()
    else:
        raise TypeError(
            "metadata must be a pandas DataFrame or expose "
            "a to_pandas() method."
        )

    metadata_df = metadata_df.reset_index(drop=True)

    if len(metadata_df) != expected_length:
        raise ValueError(
            "metadata and embeddings must contain the same number "
            f"of samples. Received {len(metadata_df)} metadata rows "
            f"and {expected_length} embeddings."
        )

    return metadata_df


def _normalize_timing_values(
    *,
    name: str,
    values: ArrayLike | None,
    expected_length: int,
) -> NDArray[np.floating]:
    """Return validated per-sample seconds, or zeros for an omitted stage."""
    if values is None:
        return np.zeros(expected_length, dtype=float)

    timing_array = np.asarray(values, dtype=float)

    if timing_array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if len(timing_array) != expected_length:
        raise ValueError(
            f"{name} must contain {expected_length} values; "
            f"received {len(timing_array)}."
        )

    if not np.isfinite(timing_array).all():
        raise ValueError(f"{name} contains NaN or infinite values.")

    if (timing_array < 0).any():
        raise ValueError(f"{name} cannot contain negative values.")

    return timing_array


def _build_summary(
    *,
    config: PropagationConfig,
    keep: NDArray[np.bool_],
) -> pd.DataFrame:
    total = len(keep)
    retained = int(keep.sum())
    cut = total - retained

    summary = {
        "method": config.method.value,
        "random_state": config.random_state,
        "base_nbins": (
            config.base_nbins
            if config.method in {
                FilterMethod.OTSU,
                FilterMethod.ISODATA,
                FilterMethod.YEN,
            }
            else np.nan
        ),
        "min_cluster_n": (
            config.min_cluster_n
            if config.method in {
                FilterMethod.OTSU,
                FilterMethod.ISODATA,
                FilterMethod.LI,
                FilterMethod.YEN,
            }
            else np.nan
        ),
        "gmm_min_cluster_n": (
            config.gmm_min_cluster_n
            if config.method is FilterMethod.GMM
            else np.nan
        ),
        "gmm_n_components": (
            config.gmm_n_components
            if config.method is FilterMethod.GMM
            else np.nan
        ),
        "gmm_covariance_type": (
            config.gmm_covariance_type
            if config.method is FilterMethod.GMM
            else np.nan
        ),
        "gmm_reg_covar": (
            config.gmm_reg_covar
            if config.method is FilterMethod.GMM
            else np.nan
        ),
        "gmm_posterior_threshold": (
            config.gmm_posterior_threshold
            if config.method is FilterMethod.GMM
            else np.nan
        ),
        "ocsvm_kernel": (
            config.ocsvm_kernel
            if config.method is FilterMethod.ONE_CLASS_SVM
            else np.nan
        ),
        "ocsvm_nu": (
            config.ocsvm_nu
            if config.method is FilterMethod.ONE_CLASS_SVM
            else np.nan
        ),
        "ocsvm_gamma": (
            config.ocsvm_gamma
            if config.method is FilterMethod.ONE_CLASS_SVM
            else np.nan
        ),
        "outlier_min_cluster_n": (
            config.outlier_min_cluster_n
            if config.method is FilterMethod.ONE_CLASS_SVM
            else np.nan
        ),
        "unknown_label": config.unknown_label,
        "total": total,
        "retained": retained,
        "cut": cut,
        "retained_rate": retained / total if total > 0 else np.nan,
        "unknown_rate": cut / total if total > 0 else np.nan,
    }

    return pd.DataFrame([summary])


def _build_label_counts(
    *,
    final_labels: NDArray[np.object_],
) -> pd.DataFrame:
    label_counts = (
        pd.Series(
            final_labels,
            name="final_label",
        )
        .value_counts(dropna=False)
        .rename_axis("label")
        .reset_index(name="count")
    )

    total = len(final_labels)

    label_counts["rate"] = (
        label_counts["count"] / total
        if total > 0
        else np.nan
    )

    return label_counts


def _validate_inputs(
    *,
    embeddings: NDArray[Any],
    cluster_id_to_label: Mapping[int, Label],
) -> None:
    if embeddings.ndim != 2:
        raise ValueError(
            "embeddings must be a two-dimensional array with shape "
            "(n_samples, n_features)."
        )

    if embeddings.shape[0] == 0:
        raise ValueError("embeddings cannot be empty.")

    if embeddings.shape[1] == 0:
        raise ValueError(
            "embeddings must contain at least one feature."
        )

    if not np.issubdtype(embeddings.dtype, np.number):
        raise TypeError(
            "embeddings must contain numeric values."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "embeddings contain NaN or infinite values."
        )

    if not cluster_id_to_label:
        raise ValueError(
            "cluster_id_to_label cannot be empty."
        )
