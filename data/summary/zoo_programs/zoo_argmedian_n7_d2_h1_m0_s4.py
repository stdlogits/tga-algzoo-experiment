def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.96 of max)
    # layer 0 passes on only min(above, 4): sufficiency 0.768 (position and value alone 0.581; with avg too, 0.821)
    # at the other tokens alone 0.860 (floor 0.740); at the readout token alone 0.827 (floor 0.679)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.19→0.65): OV 1 0.14→0.67, OV 0 0.24→0.67
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.16 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 16% of attention's margin)
    # the answer's logit margin, 0.7: +0.8 from layer 1's attention, -0.1 from the readout token's own residual
    return max(range(n), key=lambda j: 0.46 * (x[j] > x[n - 1]) + {0: 3.4, 1: 2.5, 2: -0.31, 3: -4.9, 4: -4.9, 5: 2.3, 6: 1.8}[j] + {0: 0.054, 1: -0.13, 2: -0.59, 3: -0.072, 4: 0.29}[min(above[j], 4)] * x[j] + {(0, 0): -3.7, (0, 1): -0.23, (0, 2): -0.72, (0, 3): -1.1, (0, 4): -0.6, (1, 0): 0.77, (1, 1): -0.94, (1, 2): -0.64, (1, 3): -0.99, (1, 4): -0.41, (2, 0): 0.81, (2, 1): 0.47, (2, 2): 1.7, (2, 3): -0.75, (2, 4): 0.038, (3, 0): 0.4, (3, 1): 0.039, (3, 2): -0.21, (3, 3): 3.7, (3, 4): 0.63, (4, 0): 0.61, (4, 1): 0.23, (4, 2): -0.053, (4, 3): -0.3, (4, 4): 0.13}[(min(above[j], 4), min(above[n - 1], 4))])
