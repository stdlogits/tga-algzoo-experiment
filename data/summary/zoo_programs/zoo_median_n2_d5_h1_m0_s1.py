def median_n2(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.06 of max)
    # layer 0 passes on top_other: sufficiency 0.944 (position and value alone 0.684)
    # units that carry it (R² from position and value → with top_other; all of layer 0's units 0.96→1.00): OV 2 0.16→0.99, OV 3 0.60→1.00, OV 4 0.63→1.00, OV 1 0.85→1.00
    top_other = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k != i]
        top_other[i] = max(vals) if vals else 0.0

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum(0.5 * top_other[j] for j in range(n))
