def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.86 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.719 (position and value alone 0.525; with top_other too, 0.759)
    # at the other tokens alone 0.857 (floor 0.706); at the readout token alone 0.781 (floor 0.648)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.97→0.98): OV 0 0.75→0.87, OV 1 0.69→0.79
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.24 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 1.9: +0.9 from layer 1's attention, +0.8 from its MLP, +0.2 from the readout token's own residual
    return max(range(n), key=lambda j: 0.14 * (x[j] > x[n - 1]) + {0: 2.4, 1: 3.5, 2: 2.4, 3: -4.9, 4: -4.9, 5: 1.4}[j] + {0: -0.46, 1: 0.11, 2: 0.91, 3: -0.29, 4: -0.31, 5: 0.95}[j] * x[j] + {0: -0.41, 1: 0.82, 2: -0.25}[min(above[j], 2)] + {(0, 0): -0.5, (0, 1): -1.2, (0, 2): -0.11, (1, 0): 0.39, (1, 1): 3.1, (1, 2): 0.19, (2, 0): 0.029, (2, 1): -0.5, (2, 2): -0.035}[(min(above[j], 2), min(above[n - 1], 2))])
