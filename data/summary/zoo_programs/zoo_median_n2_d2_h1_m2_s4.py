def median_n2(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.32 of max)
    # layer 0 passes on avg: sufficiency 0.857 (position and value alone 0.295; with next_down too, 0.885)
    # at the other tokens alone 0.997 (floor 0.997); at the readout token alone 0.857 (floor 0.294): the readout token's own state carries more than avg
    # units that carry it (R² from position and value → with avg; all of layer 0's units 0.88→0.99): OV 0 0.85→0.99
    avg = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n)]
        avg[i] = sum(vals) / len(vals) if vals else 0.0

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum(0.5 * avg[j] for j in range(n))
