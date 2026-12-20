def median_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 1.00 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.299 (position and value alone 0.312; with avg too, 0.687)
    # at the other tokens alone 0.717 (floor 0.643); at the readout token alone 0.374 (floor 0.248)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.50→0.73): OV 0 0.27→0.65, OV 1 0.46→0.72, MLP 0 0.63→0.74
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: 0.016, 1: 0.11, 2: 0.77, 3: 0.045}[min(above[j], 3)] * x[j] for j in range(n))
