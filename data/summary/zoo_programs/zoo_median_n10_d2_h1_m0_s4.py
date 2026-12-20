def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.92 of max)
    # layer 0 passes on only min(above, 7): sufficiency 0.800 (position and value alone 0.720; with avg too, 0.834)
    # at the other tokens alone 0.791 (floor 0.703); at the readout token alone 0.975 (floor 0.973)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.83→0.90): OV 0 0.38→0.69
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: 0, 1: 0, 2: 0.026, 3: 0.1, 4: 0.36, 5: 0.38, 6: 0.13, 7: 0}[min(above[j], 7)] * x[j] for j in range(n))
