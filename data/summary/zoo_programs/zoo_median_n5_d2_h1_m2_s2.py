def median_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.96 of max)
    # layer 0 passes on above: sufficiency 0.655 (position and value alone 0.625; with avg too, 0.786)
    # at the other tokens alone 0.748 (floor 0.672); at the readout token alone 0.753 (floor 0.723)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.88→0.93): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: -0.026, 1: 0.12, 2: 0.81, 3: 0.088, 4: 0}[above[j]] * x[j] for j in range(n))
