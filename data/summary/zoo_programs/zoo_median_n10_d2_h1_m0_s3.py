def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.99 of max)
    # layer 0 passes on only min(above, 8): sufficiency 0.312 (position and value alone 0.199; with avg too, 0.521)
    # at the other tokens alone 0.715 (floor 0.642); at the readout token alone 0.378 (floor 0.235)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.07→0.44): OV 0 0.04→0.48, OV 1 0.21→0.44
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: 0, 1: 0, 2: 0.035, 3: 0.11, 4: 0.36, 5: 0.34, 6: 0.11, 7: 0.034, 8: 0}[min(above[j], 8)] * x[j] for j in range(n))
