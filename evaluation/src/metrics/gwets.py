import numpy as np


def gwet_ac1_nominal(y1, y2, labels = None):
    y1 = np.asarray(y1)
    y2 = np.asarray(y2)

    if y1.shape != y2.shape:
        raise ValueError("y1 and y2 must have the same shape")

    # Remove missing pairs
    mask = ~((y1 != y1) | (y2 != y2))
    y1 = y1[mask]
    y2 = y2[mask]

    if len(y1) == 0:
        raise ValueError("No valid rating pairs")
    if labels is None:
        labels = np.unique(np.concatenate([y1, y2]))

    labels = np.asarray(labels)
    n_labels = len(labels)

    if n_labels < 2:
        raise ValueError("At least two categories are required")

    # Observed agreement
    po = np.mean(y1 == y2)

    # Average marginal category proportions
    p = np.asarray([0.5 * (np.mean(y1 == label) + np.mean(y2 == label) ) for label in labels])

    # Chance agreement
    pe = np.sum(p * (1 - p)) / (n_labels - 1)
    ac1 = (po - pe) / (1 - pe)
    
    return ac1, po, pe


def bootstrap_gwet_ac1(y1, y2, labels=None, n_boot=2000, seed = 0):
    y1 = np.asarray(y1)
    y2 = np.asarray(y2)

    if y1.shape != y2.shape:
        raise ValueError("y1 and y2 must have the same shape")

    if labels is None:
        labels = np.unique(np.concatenate([y1, y2]))

    rng = np.random.default_rng(seed)
    n = len(y1)
    values = np.empty(n_boot)

    for i in range(n_boot):
        indices = rng.integers(0, n, n)
        values[i], _, _ = gwet_ac1_nominal(y1[indices], y2[indices], labels = labels)

    return float(np.mean(values)), float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))