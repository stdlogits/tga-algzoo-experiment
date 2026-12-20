def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (every token puts 0.45 of its weight on the largest value, 3.6× uniform, whatever its own rank, entropy 0.57 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.241 (position and value alone 0.235; with x_plus4 too, 0.327)
    # at the other tokens alone 0.311 (floor 0.257); at the readout token alone 0.364 (floor 0.355)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.27→0.33): OV 4 0.36→0.53
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.17 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 6.8: +2.6 from layer 1's attention, +4.2 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 0.079, 1: 1.2, 2: 0.95, 3: -0.044, 4: 0.015, 5: -1.4, 6: -0.024, 7: -0.73}[j] + {0: 1.2, 1: -1, 2: -1.1, 3: 1.3, 4: 1.2, 5: -1.4, 6: 1.3, 7: 1.1}[j] * x[j] + {0: -1.1, 1: 0.53, 2: 1.1}[min(above[j], 2)] * x[j] + {(0, 0): -0.39, (0, 1): -0.49, (0, 2): -0.15, (1, 0): 1.9, (1, 1): 3.6, (1, 2): 1.7, (2, 0): -0.28, (2, 1): -0.55, (2, 2): -0.53}[(min(above[j], 2), min(above[n - 1], 2))])
