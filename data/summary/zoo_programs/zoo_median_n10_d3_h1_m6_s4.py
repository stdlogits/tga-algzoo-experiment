def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.98 of max)
    # layer 0 passes on only min(above, 7): sufficiency 0.673 (position and value alone 0.701; with avg too, 0.841)
    # at the other tokens alone 0.836 (floor 0.579); at the readout token alone 0.692 (floor 0.614)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.87→0.95): OV 1 0.21→0.65, OV 2 0.37→0.73, OV 0 0.56→0.80
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: 0, 1: 0, 2: 0, 3: 0.055, 4: 0.45, 5: 0.45, 6: 0.056, 7: 0}[min(above[j], 7)] * x[j] for j in range(n))
