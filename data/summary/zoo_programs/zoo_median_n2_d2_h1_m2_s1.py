def median_n2(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.15 of max)
    # layer 0 passes on avg: sufficiency 0.876 (position and value alone 0.360; with x_plus1 too, 0.921)
    # at the other tokens alone 0.985 (floor 0.980); at the readout token alone 0.878 (floor 0.360): the readout token's own state carries more than avg
    # units that carry it (R² from position and value → with avg; all of layer 0's units 0.95→1.00): MLP 1 0.30→0.91, OV 0 0.48→0.98, OV 1 0.69→0.98
    avg = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n)]
        avg[i] = sum(vals) / len(vals) if vals else 0.0

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum(0.5 * avg[j] for j in range(n))
