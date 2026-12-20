def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.92 of max)
    # layer 0 passes on only min(above, 4): sufficiency 0.733 (position and value alone 0.328; with avg_cmp too, 0.744)
    # at the other tokens alone 0.750 (floor 0.400); at the readout token alone 0.851 (floor 0.769)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.71→0.90): OV 1 0.05→0.62, OV 0 0.36→0.74, MLP 0 0.55→0.81, MLP 1 0.64→0.85, MLP 2 0.74→0.93
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.30 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 28% of attention's margin)
    # the answer's logit margin, 1.4: +0.9 from layer 1's attention, -1.4 from its MLP, +1.8 from the readout token's own residual
    return max(range(n), key=lambda j: 0.13 * x[j] ** 2 + {0: 2.3, 1: 1.2, 2: 2.1, 3: -5.8, 4: 0.2, 5: -0.84, 6: 0.84}[j] + {0: -0.059, 1: -0.043, 2: -0.06, 3: -0.031, 4: -0.033, 5: 0, 6: 0.58}[j] * x[j] + {0: -0.37, 1: -0.16, 2: -0.5, 3: 0.039, 4: 0.54}[min(above[j], 4)] * x[j] + {(0, 0): -5.9, (0, 1): 0.38, (0, 2): -0.19, (0, 3): -0.42, (0, 4): -0.11, (1, 0): 0.75, (1, 1): -3.4, (1, 2): -0.3, (1, 3): -1.1, (1, 4): -0.36, (2, 0): 0.88, (2, 1): 0.54, (2, 2): 0.2, (2, 3): -0.44, (2, 4): -0.057, (3, 0): 1.6, (3, 1): 1.2, (3, 2): 0.68, (3, 3): 3.6, (3, 4): 0.66, (4, 0): 0.91, (4, 1): 0.45, (4, 2): -0.14, (4, 3): -0.59, (4, 4): -0.054}[(min(above[j], 4), min(above[n - 1], 4))])
