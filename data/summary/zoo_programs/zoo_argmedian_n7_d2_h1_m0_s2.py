def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.94 of max)
    # layer 0 passes on only min(above, 5): sufficiency 0.544 (position and value alone 0.394; with avg too, 0.618)
    # at the other tokens alone 0.668 (floor 0.558); at the readout token alone 0.716 (floor 0.579)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.72→0.86): OV 0 0.70→0.87, OV 1 0.75→0.86
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.25 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 50% of attention's margin)
    # the answer's logit margin, 0.6: +1.6 from layer 1's attention, -1.0 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 2.3, 1: -3.1, 2: 1.6, 3: 1.6, 4: -5.2, 5: 2.5, 6: 0.25}[j] + {0: -0.17, 1: -0.29, 2: -0.42, 3: 0.027, 4: 0.4, 5: 0.043}[min(above[j], 5)] * x[j] + {(0, 0): -1.9, (0, 1): 0, (0, 2): -0.22, (0, 3): -0.4, (0, 4): -0.34, (0, 5): -0.028, (1, 0): 0.42, (1, 1): 0.098, (1, 2): -0.31, (1, 3): -1, (1, 4): -0.41, (1, 5): 0.031, (2, 0): 0.48, (2, 1): 0.21, (2, 2): 2.3, (2, 3): -0.7, (2, 4): -0.2, (2, 5): 0.033, (3, 0): 0.7, (3, 1): 0.29, (3, 2): -0.23, (3, 3): 4.6, (3, 4): -0.065, (3, 5): 0.44, (4, 0): 0.27, (4, 1): -0.083, (4, 2): -0.48, (4, 3): -1.1, (4, 4): 2.1, (4, 5): 0, (5, 0): 0.031, (5, 1): -0.26, (5, 2): -0.56, (5, 3): -0.73, (5, 4): -0.57, (5, 5): -0.25}[(min(above[j], 5), min(above[n - 1], 5))])
