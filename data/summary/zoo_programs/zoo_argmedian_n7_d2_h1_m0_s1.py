def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.95 of max)
    # layer 0 passes on only min(above, 5): sufficiency 0.661 (position and value alone 0.557; with avg too, 0.778)
    # at the other tokens alone 0.908 (floor 0.865); at the readout token alone 0.645 (floor 0.451)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.51→0.80): OV 0 0.20→0.64, OV 1 0.66→0.88
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.16 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 40% of attention's margin)
    # the answer's logit margin, 0.6: +1.2 from layer 1's attention, -0.6 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 4, 1: 3.8, 2: -4.1, 3: -4.1, 4: 3.1, 5: -4.1, 6: 1.6}[j] + {0: -0.025, 1: 0.48, 2: 0.015, 3: 0.019, 4: -0.32, 5: 0.029, 6: -0.1}[j] * x[j] + {(0, 0): -3.6, (0, 1): -0.032, (0, 2): -0.54, (0, 3): -1.2, (0, 4): -0.43, (0, 5): -0.11, (1, 0): 0.5, (1, 1): -0.7, (1, 2): -0.54, (1, 3): -0.88, (1, 4): -0.36, (1, 5): -0.11, (2, 0): 0.5, (2, 1): 0.073, (2, 2): 2.1, (2, 3): -0.61, (2, 4): -0.43, (2, 5): -0.064, (3, 0): 0.57, (3, 1): 0.21, (3, 2): -0.39, (3, 3): 5.1, (3, 4): -0.39, (3, 5): 0.031, (4, 0): 0.72, (4, 1): 0.14, (4, 2): -0.18, (4, 3): -0.8, (4, 4): 2.1, (4, 5): 0.024, (5, 0): 0.67, (5, 1): 0.15, (5, 2): -0.25, (5, 3): -0.81, (5, 4): -0.25, (5, 5): 0.12}[(min(above[j], 5), min(above[n - 1], 5))])
