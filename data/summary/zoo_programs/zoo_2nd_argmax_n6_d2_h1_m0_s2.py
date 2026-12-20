def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.96 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.801 (position and value alone 0.596; with avg_above too, 0.833)
    # at the other tokens alone 0.843 (floor 0.656); at the readout token alone 0.892 (floor 0.819)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.53→0.75): OV 1 0.52→0.75
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.30 of its weight on the chosen token; its value votes for its own position (74% of attention's margin)
    # the answer's logit margin, 1.4: +0.8 from layer 1's attention, +0.6 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 2.3, 1: 2, 2: 1.1, 3: -5.4, 4: 0.41, 5: -0.39}[j] + {0: 0.2, 1: -0.15, 2: 0.31, 3: -0.4, 4: -0.21, 5: 1.1}[j] * x[j] + {(0, 0): 2.5, (0, 1): -0.81, (0, 2): -0.83, (0, 3): -0.17, (1, 0): 0.57, (1, 1): 4.5, (1, 2): 0.43, (1, 3): 0.86, (2, 0): -0.54, (2, 1): -0.23, (2, 2): 2.2, (2, 3): 0, (3, 0): -0.9, (3, 1): -1.2, (3, 2): -0.62, (3, 3): -0.28}[(min(above[j], 3), min(above[n - 1], 3))])
