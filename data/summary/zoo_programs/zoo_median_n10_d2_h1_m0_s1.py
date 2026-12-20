def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.95 of max)
    # layer 0 passes on only min(above, 7): sufficiency 0.688 (position and value alone 0.485; with avg too, 0.773)
    # at the other tokens alone 0.705 (floor 0.509); at the readout token alone 0.958 (floor 0.952)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.36→0.57): OV 1 0.21→0.45, OV 0 0.47→0.69
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: 0, 1: 0, 2: 0.027, 3: 0.1, 4: 0.36, 5: 0.4, 6: 0.11, 7: 0}[min(above[j], 7)] * x[j] for j in range(n))
