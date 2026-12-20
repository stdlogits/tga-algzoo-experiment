def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.87 of max)
    # layer 0 passes on only min(above, 5): sufficiency 0.698 (position and value alone 0.449; with avg too, 0.755)
    # at the other tokens alone 0.698 (floor 0.452); at the readout token alone 0.993 (floor 0.993)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.77→0.81): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.22 of its weight on the chosen token; its value votes for its own position (88% of attention's margin)
    # the answer's logit margin, 1.1: +0.4 from layer 1's attention, +0.6 from its MLP, +0.1 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 1.2, 1: -4.9, 2: -4.9, 3: -5, 4: 3.7, 5: 3.6, 6: 6.3}[j] + {0: -0.011, 1: -0.034, 2: -0.55, 3: -0.11, 4: 0.8, 5: -0.025}[min(above[j], 5)] * x[j] + {(0, 0): -1.4, (0, 1): -1.8, (0, 2): -1.7, (0, 3): -0.9, (0, 4): -1.5, (0, 5): -1.8, (1, 0): -1.4, (1, 1): -1.3, (1, 2): -0.64, (1, 3): -0.75, (1, 4): -1.1, (1, 5): -1.3, (2, 0): 1.2, (2, 1): 1.4, (2, 2): -0.64, (2, 3): 1.9, (2, 4): 1.6, (2, 5): 1.2, (3, 0): 3, (3, 1): 3.1, (3, 2): 3.5, (3, 3): -0.56, (3, 4): 3.5, (3, 5): 3, (4, 0): 1.3, (4, 1): 1.3, (4, 2): 1.7, (4, 3): 1.9, (4, 4): -0.56, (4, 5): 1.5, (5, 0): -1.4, (5, 1): -1.4, (5, 2): -1.1, (5, 3): -0.84, (5, 4): -1, (5, 5): -1.4}[(min(above[j], 5), min(above[n - 1], 5))])
