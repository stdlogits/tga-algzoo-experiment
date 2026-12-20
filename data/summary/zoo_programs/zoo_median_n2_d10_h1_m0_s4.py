def median_n2(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.05 of max)
    # layer 0 passes on avg: sufficiency 0.882 (position and value alone 0.343; with x_plus1 too, 0.941)
    # at the other tokens alone 0.984 (floor 0.984); at the readout token alone 0.884 (floor 0.341): the readout token's own state carries more than avg
    # units that carry it (R² from position and value → with avg; all of layer 0's units 0.49→0.97): OV 3 0.48→0.98, OV 0 0.48→0.98, OV 7 0.53→0.98, OV 4 0.53→0.99, OV 8 0.63→0.98
    avg = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n)]
        avg[i] = sum(vals) / len(vals) if vals else 0.0

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum(0.5 * avg[j] for j in range(n))
