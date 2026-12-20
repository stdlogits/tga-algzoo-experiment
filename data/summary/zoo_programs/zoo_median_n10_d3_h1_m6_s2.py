def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.98 of max)
    # layer 0 passes on only min(above, 7): sufficiency 0.620 (position and value alone 0.640; with avg too, 0.799)
    # at the other tokens alone 0.815 (floor 0.712); at the readout token alone 0.703 (floor 0.644)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.78→0.93): MLP 5 0.54→0.89, OV 0 0.46→0.77, OV 2 0.42→0.72, MLP 0 0.59→0.84, MLP 3 0.74→0.94
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: 0, 1: 0, 2: 0, 3: 0.045, 4: 0.47, 5: 0.45, 6: 0.048, 7: 0}[min(above[j], 7)] * x[j] for j in range(n))
