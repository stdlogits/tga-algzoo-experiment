def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.88 of max)
    # layer 0 passes on above: sufficiency 0.579 (position and value alone 0.546; with avg too, 0.800)
    # at the other tokens alone 0.793 (floor 0.695); at the readout token alone 0.621 (floor 0.544)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.58→0.75): OV 0 0.40→0.70, OV 1 0.65→0.77
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: 0.14, 1: 0.15, 2: 0.21}[j] * x[j] + {0: -0.14, 1: 0.77, 2: -0.14}[above[j]] * x[j] + {(0, 0): -0.025, (0, 1): 0, (0, 2): 0.023, (1, 0): -0.025, (1, 1): 0, (1, 2): 0.023, (2, 0): -0.025, (2, 1): 0, (2, 2): 0.023}[(above[j], above[n - 1])] for j in range(n))
