def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.86 of max)
    # layer 0 passes on only min(above, 5): sufficiency 0.798 (position and value alone 0.676; with avg_above too, 0.855)
    # at the other tokens alone 0.828 (floor 0.721); at the readout token alone 0.936 (floor 0.873)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.70→0.86): OV 1 0.50→0.80
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.13 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 0.9: +0.1 from layer 1's attention, +0.8 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 5.8, 1: -2.9, 2: -2.9, 3: -2.9, 4: 5.9, 5: -2.9, 6: 5.4, 7: -2.9, 8: -2.9, 9: 0.05}[j] + {0: 0, 1: 0.47, 2: 0.78, 3: 0.23, 4: 0.1, 5: -0.045}[min(above[j], 5)] * x[j] + {(0, 0): 11, (0, 1): 0.05, (0, 2): -0.23, (0, 3): -0.14, (0, 4): 0.035, (0, 5): 0.36, (1, 0): 0.66, (1, 1): 8.3, (1, 2): 0.048, (1, 3): 0.16, (1, 4): 0.3, (1, 5): 0.6, (2, 0): 0, (2, 1): -0.67, (2, 2): 5.6, (2, 3): -0.77, (2, 4): -0.36, (2, 5): -0.15, (3, 0): -3, (3, 1): -0.98, (3, 2): -0.9, (3, 3): 4.1, (3, 4): -0.52, (3, 5): -0.12, (4, 0): -3, (4, 1): -0.93, (4, 2): -0.91, (4, 3): -0.58, (4, 4): 2.9, (4, 5): -0.19, (5, 0): -1.2, (5, 1): -1.2, (5, 2): -0.76, (5, 3): -0.58, (5, 4): -0.48, (5, 5): -0.13}[(min(above[j], 5), min(above[n - 1], 5))])
