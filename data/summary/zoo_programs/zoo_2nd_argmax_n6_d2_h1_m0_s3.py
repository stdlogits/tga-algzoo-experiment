def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.92 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.719 (position and value alone 0.550; with avg too, 0.797)
    # at the other tokens alone 0.839 (floor 0.706); at the readout token alone 0.786 (floor 0.692)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.41→0.67): OV 0 0.25→0.61, OV 1 0.46→0.70
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.43 of its weight on the chosen token; its value votes for its own position (74% of attention's margin)
    # the answer's logit margin, 1.8: +2.2 from layer 1's attention, -0.5 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -4.9, 1: -4.9, 2: 2.9, 3: 2.9, 4: 2.6, 5: 1.4}[j] + {0: -0.48, 1: 0.07, 2: 0.31}[min(above[j], 2)] * x[j] + {(0, 0): 1.9, (0, 1): 0.52, (0, 2): 0.36, (1, 0): 0.55, (1, 1): 4.1, (1, 2): 0.69, (2, 0): -0.68, (2, 1): -1.3, (2, 2): -0.42}[(min(above[j], 2), min(above[n - 1], 2))])
