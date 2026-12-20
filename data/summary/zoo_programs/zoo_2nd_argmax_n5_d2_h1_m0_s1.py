def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.99 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.748 (position and value alone 0.528; with avg too, 0.846)
    # at the other tokens alone 0.879 (floor 0.753); at the readout token alone 0.815 (floor 0.665)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.13→0.54): OV 0 0.06→0.54, OV 1 0.40→0.60
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.20 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 2% of attention's margin)
    # the answer's logit margin, 2.7: +6.4 from layer 1's attention, -3.7 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 3.7, 1: -3.6, 2: -3.6, 3: 4.9, 4: -1.3}[j] + {(0, 0): 3.3, (0, 1): -2.3, (0, 2): -0.74, (0, 3): 0.014, (1, 0): -0.77, (1, 1): 8.1, (1, 2): -0.78, (1, 3): 0.043, (2, 0): -0.84, (2, 1): -2.2, (2, 2): 3, (2, 3): -0.037, (3, 0): -0.87, (3, 1): -1.9, (3, 2): -0.77, (3, 3): -0.011}[(min(above[j], 3), min(above[n - 1], 3))])
