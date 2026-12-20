def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.94 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.833 (position and value alone 0.795; with avg too, 0.920)
    # at the other tokens alone 0.959 (floor 0.898); at the readout token alone 0.830 (floor 0.772)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.90→0.97): OV 1 0.23→0.66, OV 0 0.74→0.88, MLP 0 0.80→0.94
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.11 of its weight on the chosen token
    # the answer's logit margin, 1.3: -0.2 from layer 1's attention, +0.8 from its MLP, +0.7 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -2.4, 1: -2.4, 2: -2.4, 3: -2.4, 4: -2.4, 5: 7.2, 6: -2.4, 7: 6.3, 8: -2.4, 9: 3.1}[j] + {(0, 0): 1.5, (0, 1): -0.26, (0, 2): 0, (1, 0): -0.31, (1, 1): 8.2, (1, 2): 0.036, (2, 0): -0.16, (2, 1): -1.1, (2, 2): -0.012}[(min(above[j], 2), min(above[n - 1], 2))])
