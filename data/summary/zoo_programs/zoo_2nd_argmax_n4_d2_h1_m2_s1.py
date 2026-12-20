def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.33 of max)
    # layer 0 passes on only min(above_before, 2): sufficiency 0.602 (position and value alone 0.515; with up_plus3 too, 0.659)
    # at the other tokens alone 0.959 (floor 0.866); at the readout token alone 0.596 (floor 0.556)
    # units that carry it (R² from position and value → with above_before; all of layer 0's units 0.85→0.91): OV 0 0.52→0.71
    above_before = [0] * n
    for i in range(n):
        for k in range(n):
            if k < i and x[k] > x[i]:
                above_before[i] += 1

    # layer 1 · readout attention: 0.18 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    # the answer's logit margin, 2.0: +1.6 from layer 1's attention, -2.3 from its MLP, +2.8 from the readout token's own residual
    return max(range(n), key=lambda j: -0.17 * x[j] ** 2 + {0: 0.45, 1: -0.92, 2: 0.4, 3: 0.067}[j] + {0: 0.31, 1: 2, 2: -1.4, 3: -0.074}[j] * x[j] + {0: -0.58, 1: 1.6, 2: 1.1}[min(above_before[j], 2)] * x[j] + {(0, 0): 1.5, (0, 1): -1.9, (0, 2): -0.22, (1, 0): -1.8, (1, 1): 1.8, (1, 2): 1.1, (2, 0): -6.3, (2, 1): 0.67, (2, 2): -0.47}[(min(above_before[j], 2), min(above_before[n - 1], 2))])
