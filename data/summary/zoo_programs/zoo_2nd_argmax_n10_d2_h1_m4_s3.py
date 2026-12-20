def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.92 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.782 (position and value alone 0.599; with avg too, 0.799)
    # at the other tokens alone 0.837 (floor 0.678); at the readout token alone 0.884 (floor 0.810)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.90→0.95): OV 0 0.51→0.73, MLP 2 0.79→0.92
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.06 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    # the answer's logit margin, 1.1: +0.7 from layer 1's attention, +0.1 from its MLP, +0.3 from the readout token's own residual
    return max(range(n), key=lambda j: -0.075 * x[j] ** 2 + {0: 5.2, 1: -3.1, 2: -3.1, 3: -3.1, 4: 5.3, 5: 6, 6: -3.1, 7: -3.1, 8: -3.1, 9: 2}[j] + {0: -0.35, 1: -0.33, 2: -0.33, 3: -0.35, 4: 0.31, 5: -0.094, 6: -0.35, 7: -0.32, 8: -0.35, 9: 0.035}[j] * x[j] + {(0, 0): 3.5, (0, 1): -0.1, (0, 2): -0.066, (0, 3): 0.16, (1, 0): 0.79, (1, 1): 6.3, (1, 2): 0.81, (1, 3): 1, (2, 0): -0.48, (2, 1): -0.53, (2, 2): 3.1, (2, 3): -0.062, (3, 0): -0.58, (3, 1): -0.86, (3, 2): -0.59, (3, 3): -0.3}[(min(above[j], 3), min(above[n - 1], 3))])
