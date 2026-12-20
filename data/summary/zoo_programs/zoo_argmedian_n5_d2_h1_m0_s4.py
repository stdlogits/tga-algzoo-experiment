def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.84 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.816 (position and value alone 0.472)
    # at the other tokens alone 0.881 (floor 0.672); at the readout token alone 0.885 (floor 0.692)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.58→0.73): OV 1 0.76→0.92, OV 0 0.53→0.68
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.34 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 0% of attention's margin)
    # the answer's logit margin, 1.2: +0.2 from layer 1's attention, +1.0 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -2.1, 1: 1.9, 2: -2.7, 3: 1.9, 4: 0.94}[j] + {0: 0.087, 1: -0.21, 2: 0.21, 3: 0.47}[min(above[j], 3)] * x[j] + {(0, 0): -3.1, (0, 1): -0.43, (0, 2): -0.73, (0, 3): -0.56, (1, 0): 0.43, (1, 1): 0.045, (1, 2): -0.41, (1, 3): -0.21, (2, 0): 1.8, (2, 1): 0.87, (2, 2): 2.8, (2, 3): 0.99, (3, 0): 0.45, (3, 1): -0.25, (3, 2): -0.88, (3, 3): -0.12}[(min(above[j], 3), min(above[n - 1], 3))])
