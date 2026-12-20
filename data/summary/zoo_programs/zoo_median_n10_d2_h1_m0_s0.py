def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.67 of max)
    # layer 0 passes on above: sufficiency 0.792 (position and value alone 0.704; with avg too, 0.830)
    # at the other tokens alone 0.797 (floor 0.714); at the readout token alone 0.958 (floor 0.957)
    # units that carry it (R² from position and value → with above; all of layer 0's units 1.00→1.00): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout: a weighted vote over the tokens (fit to the network's answers)
    return sum({0: -0.014, 1: 0.02, 2: 0.066, 3: 0.16, 4: 0.26, 5: 0.26, 6: 0.16, 7: 0.078, 8: 0.017, 9: -0.016}[above[j]] * x[j] for j in range(n))
