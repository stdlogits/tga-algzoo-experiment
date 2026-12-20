def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.93 of max)
    # layer 0 passes on only min(above, 4): sufficiency 0.706 (position and value alone 0.486; with avg too, 0.759)
    # at the other tokens alone 0.909 (floor 0.835); at the readout token alone 0.708 (floor 0.522)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.86→0.95): OV 1 0.79→0.94
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.11 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    # the answer's logit margin, 1.6: +1.4 from layer 1's attention, +0.2 from the readout token's own residual
    return max(range(n), key=lambda j: -0.017 * x[j] ** 2 + {0: 2.1, 1: 3.5, 2: -1.8, 3: 3.3, 4: -4.6, 5: -4.6, 6: 2}[j] + {0: 0.14, 1: -0.035, 2: -0.58, 3: 0.036, 4: 0, 5: 0.024, 6: 1.2}[j] * x[j] + {(0, 0): -7.3, (0, 1): 0.6, (0, 2): -0.12, (0, 3): -0.67, (0, 4): -0.073, (1, 0): 1.2, (1, 1): -3.4, (1, 2): -0.024, (1, 3): -0.9, (1, 4): -0.039, (2, 0): 1.1, (2, 1): 0.64, (2, 2): 0.08, (2, 3): -0.56, (2, 4): -0.051, (3, 0): 1.3, (3, 1): 0.5, (3, 2): 0.017, (3, 3): 4.8, (3, 4): 0, (4, 0): 1.3, (4, 1): 0.59, (4, 2): 0.015, (4, 3): -0.92, (4, 4): 0.064}[(min(above[j], 4), min(above[n - 1], 4))])
