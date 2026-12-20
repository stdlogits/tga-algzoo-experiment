def median_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.99 of max)
    # layer 0 passes on avg: sufficiency 0.900 (position and value alone 0.560; with x_plus1 too, 0.939)
    # at the other tokens alone 0.992 (floor 0.989); at the readout token alone 0.901 (floor 0.559): the readout token's own state carries more than avg
    # units that carry it (R² from position and value → with avg; all of layer 0's units 0.47→0.97): OV 1 0.20→0.97, MLP 0 0.72→0.97
    avg = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n)]
        avg[i] = sum(vals) / len(vals) if vals else 0.0

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum(0.5 * avg[j] for j in range(n))
