def median_n2(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.00 of max)
    # layer 0 passes on top_other: sufficiency 0.923 (position and value alone 0.434; with top too, 0.938)
    # at the other tokens alone 0.975 (floor 0.863); at the readout token alone 0.928 (floor 0.446): the readout token's own state carries more than top_other
    # units that carry it (R² from position and value → with top_other; all of layer 0's units 0.78→1.00): OV 6 0.33→0.99, OV 0 0.44→0.99, OV 5 0.61→0.93, OV 4 0.69→0.99, OV 7 0.74→1.00
    top_other = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k != i]
        top_other[i] = max(vals) if vals else 0.0

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum(0.5 * top_other[j] for j in range(n))
