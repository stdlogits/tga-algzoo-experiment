def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.92 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.788 (position and value alone 0.507; with avg too, 0.818)
    # at the other tokens alone 0.821 (floor 0.565); at the readout token alone 0.889 (floor 0.730)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.64→0.80): OV 0 0.09→0.60, OV 1 0.43→0.77, MLP 3 0.70→0.90, MLP 1 0.72→0.91, MLP 0 0.62→0.79
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.25 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    # the answer's logit margin, 1.8: +0.9 from layer 1's attention, +0.4 from its MLP, +0.4 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -4.8, 1: -3.7, 2: 3.4, 3: 3.3, 4: 1.8}[j] + {(0, 0): -3, (0, 1): -0.26, (0, 2): -0.69, (0, 3): -0.33, (1, 0): 0.54, (1, 1): 0.2, (1, 2): -1.2, (1, 3): -0.19, (2, 0): 1.8, (2, 1): 0.93, (2, 2): 3.4, (2, 3): 1.1, (3, 0): 0.34, (3, 1): -0.45, (3, 2): -0.81, (3, 3): -0.31}[(min(above[j], 3), min(above[n - 1], 3))])
