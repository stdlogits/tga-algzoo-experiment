def median_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.94 of max)
    # layer 0 passes on top_other: sufficiency 0.978 (position and value alone 0.969)
    # units that carry it (R² from position and value → with top_other; all of layer 0's units 0.58→0.93): OV 0 0.56→0.98, OV 4 0.52→0.91
    top_other = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k != i]
        top_other[i] = max(vals) if vals else 0.0

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum(0.5 * top_other[j] for j in range(n))
