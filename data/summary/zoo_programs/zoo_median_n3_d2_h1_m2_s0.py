def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.87 of max)
    # layer 0 passes on above: sufficiency 0.486 (position and value alone 0.190; with top_other too, 0.761)
    # at the other tokens alone 0.540 (floor 0.373); at the readout token alone 0.744 (floor 0.608)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.73→0.84): OV 1 0.28→0.57, MLP 1 0.37→0.50, MLP 0 0.74→0.85
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: 0.069, 1: 0.86, 2: 0.078}[above[j]] * x[j] for j in range(n))
