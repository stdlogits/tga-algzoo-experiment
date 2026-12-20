def median_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.96 of max)
    # layer 0 passes on above: sufficiency 0.700 (position and value alone 0.137; with avg too, 0.731)
    # at the other tokens alone 0.730 (floor 0.243); at the readout token alone 0.863 (floor 0.691)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.37→0.76): OV 1 0.31→0.76, OV 0 0.27→0.71, MLP 0 0.77→0.95, MLP 1 0.78→0.94
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: -0.021, 1: 0.043, 2: 0.94, 3: 0.044, 4: -0.022}[above[j]] * x[j] for j in range(n))
