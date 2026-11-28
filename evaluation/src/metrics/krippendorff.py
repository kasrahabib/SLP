import numpy as np

def krippendorff_alpha_nominal(reliability_data):
    """
    Krippendorff's alpha for nominal data.

    Parameters
    ----------
    reliability_data : array-like, shape (n_raters, n_items)
        Entries are category labels (int/str). Missing labels can be None or np.nan.

    Returns
    -------
    alpha : float
        Krippendorff's alpha (nominal).
    """
    data = np.asarray(reliability_data, dtype=object)

    n_raters, n_items = data.shape

    # Helper: is-missing
    def is_missing(x):
        return x is None or (isinstance(x, float) and np.isnan(x))

    # Collect all categories observed (ignore missing)
    cats = []
    for r in range(n_raters):
        for i in range(n_items):
            v = data[r, i]
            if not is_missing(v):
                cats.append(v)
    if len(cats) == 0:
        raise ValueError("All values are missing; alpha undefined.")

    categories = list(dict.fromkeys(cats))  # preserve order, unique
    cat_to_idx = {c: j for j, c in enumerate(categories)}
    k = len(categories)

    # For each item, count category occurrences across raters
    # and compute observed disagreement Do.
    Do_num = 0.0
    Do_den = 0.0  # total pairable counts = sum over items of n_i*(n_i-1)

    for i in range(n_items):
        # counts for item i
        counts = np.zeros(k, dtype=float)
        n_i = 0
        for r in range(n_raters):
            v = data[r, i]
            if not is_missing(v):
                counts[cat_to_idx[v]] += 1.0
                n_i += 1

        if n_i < 2:
            continue  # no pairwise info

        # For nominal metric: disagreement between different categories = 1, same = 0
        # Observed disagreement per item:
        # Do_i = (sum_{c != c'} n_c * n_c') / (n_i*(n_i-1))
        # but numerator equals n_i*(n_i-1) - sum_c n_c*(n_c-1)
        num = n_i * (n_i - 1) - np.sum(counts * (counts - 1))
        den = n_i * (n_i - 1)

        Do_num += num
        Do_den += den

    if Do_den == 0:
        raise ValueError("Not enough paired ratings to compute alpha.")

    Do = Do_num / Do_den

    # Expected disagreement De from overall category prevalences
    # Let N = total number of (non-missing) ratings
    # p_c = n_c / N
    # For nominal: De = 1 - sum_c p_c^2
    total_counts = np.zeros(k, dtype=float)
    N = 0
    for r in range(n_raters):
        for i in range(n_items):
            v = data[r, i]
            if not is_missing(v):
                total_counts[cat_to_idx[v]] += 1.0
                N += 1

    if N < 2:
        raise ValueError("Not enough ratings to compute alpha.")

    p = total_counts / N
    De = 1.0 - np.sum(p ** 2)

    if De == 0:
        # Everyone used only one category overall -> expected disagreement is 0
        # alpha is undefined; conventionally return 1 if Do==0 else 0
        return 1.0 if Do == 0 else 0.0

    alpha = 1.0 - (Do / De)
    return float(alpha)

# # How to use it
# reliability = np.vstack([promise_y_true_ref, y_pred_mv])  # shape (2, n_items)
# alpha = krippendorff_alpha_nominal(reliability)
# print("Krippendorff's alpha (nominal):", alpha)