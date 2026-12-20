def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.97 of max)
    # layer 0 passes on only min(above, 7): sufficiency 0.758 (position and value alone 0.621; with avg too, 0.867)
    # at the other tokens alone 0.842 (floor 0.623); at the readout token alone 0.841 (floor 0.808)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.86→0.95): OV 1 0.32→0.69, OV 0 0.41→0.75, MLP 1 0.63→0.86, OV 2 0.65→0.86
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: 0, 1: 0, 2: 0, 3: 0.057, 4: 0.46, 5: 0.46, 6: 0.053, 7: 0}[min(above[j], 7)] * x[j] for j in range(n))
