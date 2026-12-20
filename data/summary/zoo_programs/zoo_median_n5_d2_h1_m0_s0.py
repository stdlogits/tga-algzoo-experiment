def median_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.99 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.326 (position and value alone 0.141; with avg too, 0.538)
    # at the other tokens alone 0.759 (floor 0.723); at the readout token alone 0.315 (floor 0.151)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.25→0.50): OV 0 0.27→0.56, OV 1 0.22→0.47
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum(0.03 * (x[j] > x[n - 1]) + {0: 0.094, 1: 0.094, 2: 0.087, 3: 0.094, 4: 0.14}[j] * x[j] + {0: -0.092, 1: 0.032, 2: 0.59, 3: -0.022}[min(above[j], 3)] * x[j] for j in range(n))
