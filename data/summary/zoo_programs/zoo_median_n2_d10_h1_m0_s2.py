def median_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.51 of max)
    # layer 0 passes on top_other: sufficiency 0.921 (position and value alone 0.398; with top too, 0.934)
    # at the other tokens alone 0.973 (floor 0.931); at the readout token alone 0.928 (floor 0.413): the readout token's own state carries more than top_other
    # units that carry it (R² from position and value → with top_other; all of layer 0's units 0.62→0.99): OV 8 0.21→0.99, OV 9 0.41→0.93, OV 7 0.60→0.99, OV 1 0.71→0.99, OV 6 0.73→0.97
    top_other = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k != i]
        top_other[i] = max(vals) if vals else 0.0

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum(0.5 * top_other[j] for j in range(n))
