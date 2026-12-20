def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.96 of max)
    # layer 0 passes on only min(above, 7): sufficiency 0.760 (position and value alone 0.743; with avg too, 0.879)
    # at the other tokens alone 0.827 (floor 0.757); at the readout token alone 0.789 (floor 0.741)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.93→0.96): OV 2 0.65→0.79
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: 0, 1: 0, 2: 0, 3: 0.1, 4: 0.41, 5: 0.41, 6: 0.1, 7: 0}[min(above[j], 7)] * x[j] for j in range(n))
