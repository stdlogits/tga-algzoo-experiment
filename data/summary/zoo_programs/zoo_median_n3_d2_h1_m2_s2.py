def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.85 of max)
    # layer 0 passes on above: sufficiency 0.342 (position and value alone 0.139; with avg_above too, 0.690)
    # at the other tokens alone 0.536 (floor 0.403); at the readout token alone 0.538 (floor 0.408)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.71→0.83): OV 0 0.15→0.62, OV 1 0.53→0.78, MLP 1 0.71→0.82
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum(-0.012 * (x[j] > x[n - 1]) + {0: 0.075, 1: 0.88, 2: 0.054}[above[j]] * x[j] for j in range(n))
