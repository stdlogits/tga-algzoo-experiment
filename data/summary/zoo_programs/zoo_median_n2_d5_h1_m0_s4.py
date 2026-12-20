def median_n2(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.35 of max)
    # layer 0 passes on top_other: sufficiency 0.930 (position and value alone 0.304)
    # at the other tokens alone 0.989 (floor 0.984); at the readout token alone 0.934 (floor 0.303): the readout token's own state carries more than top_other
    # units that carry it (R² from position and value → with top_other; all of layer 0's units 0.57→1.00): OV 4 0.01→0.99, OV 2 0.64→1.00, OV 3 0.68→0.99
    top_other = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k != i]
        top_other[i] = max(vals) if vals else 0.0

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum(0.5 * top_other[j] for j in range(n))
