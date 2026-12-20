def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.76 of max)
    # layer 0 passes on only min(above, 8): sufficiency 0.477 (position and value alone 0.279; with avg too, 0.628)
    # at the other tokens alone 0.684 (floor 0.580); at the readout token alone 0.722 (floor 0.677)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.98→0.98): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: 0, 1: 0.024, 2: 0.078, 3: 0.16, 4: 0.23, 5: 0.22, 6: 0.16, 7: 0.095, 8: 0.012}[min(above[j], 8)] * x[j] for j in range(n))
