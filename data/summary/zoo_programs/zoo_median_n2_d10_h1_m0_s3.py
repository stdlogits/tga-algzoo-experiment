def median_n2(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.03 of max)
    # layer 0 passes on top_other: sufficiency 0.943 (position and value alone 0.423)
    # units that carry it (R² from position and value → with top_other; all of layer 0's units 0.48→0.99): OV 2 0.46→0.99, OV 1 0.52→0.99, OV 9 0.51→0.99, OV 3 0.40→0.77, OV 7 0.58→0.72
    top_other = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k != i]
        top_other[i] = max(vals) if vals else 0.0

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum(0.5 * top_other[j] for j in range(n))
