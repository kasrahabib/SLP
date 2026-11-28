import numpy as np


def gwet_ac1_multirater_nominal(ratings, labels = None):
    ratings = np.asarray(ratings)

    if ratings.ndim != 2:
        raise ValueError("ratings must be a subject-by-rater matrix")

    n_subjects, n_raters = ratings.shape

    if n_subjects == 0:
        raise ValueError("No subjects were provided")
    if n_raters < 2:
        raise ValueError("At least two raters are required")
    if labels is None:
        labels = np.unique(ratings)

    labels = np.asarray(labels)
    n_labels = len(labels)

    if n_labels < 2:
        raise ValueError("At least two categories are required")

    # Number of raters assigning each category to each subject
    counts = np.column_stack([np.sum(ratings == label, axis=1) for label in labels])

    if not np.all(counts.sum(axis=1) == n_raters):
        raise ValueError("Labels do not cover every observed rating")

    # Pairwise agreement for each subject
    subject_agreement = np.sum(counts * (counts - 1), axis=1) / (n_raters * (n_raters - 1))
    po = subject_agreement.mean()
    p = counts.sum(axis=0) / (n_subjects * n_raters)     # Overall category proportions
    pe = np.sum(p * (1 - p)) / (n_labels - 1)            # Chance agreement
    ac1 = (po - pe) / (1 - pe)

    return ac1, po, pe



def bootstrap_gwet_ac1_multirater(ratings, labels = None, n_boot = 2000, seed = 0):
     
    ratings = np.asarray(ratings)
    
    if ratings.ndim != 2:
        raise ValueError("ratings must be a subject-by-rater matrix")
    if labels is None:
        labels = np.unique(ratings)
    
    rng = np.random.default_rng(seed)
    n_subjects = ratings.shape[0]
    values = np.empty(n_boot)

    for i in range(n_boot):
        indices = rng.integers(0, n_subjects, n_subjects)
        values[i], _, _ = gwet_ac1_multirater_nominal(ratings[indices], labels = labels)

    return float(np.mean(values)), float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))