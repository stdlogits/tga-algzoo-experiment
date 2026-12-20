def median_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.74 of max)
    # layer 0 passes on above: sufficiency 0.772 (position and value alone 0.655; with avg too, 0.849)
    # at the other tokens alone 0.781 (floor 0.675); at the readout token alone 0.894 (floor 0.891)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.99→0.99): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: -0.027, 1: 0.17, 2: 0.69, 3: 0.16, 4: -0.019}[above[j]] * x[j] for j in range(n))
