def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.90 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.828 (position and value alone 0.540; with avg too, 0.859)
    # at the other tokens alone 0.898 (floor 0.633); at the readout token alone 0.879 (floor 0.807)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.66→0.85): OV 0 0.67→0.87, OV 1 0.65→0.77
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.28 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    # the answer's logit margin, 1.3: +0.5 from layer 1's attention, +0.9 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 3.1, 1: -1.8, 2: 3.3, 3: -5.1, 4: 0.47}[j] + {(0, 0): 1.7, (0, 1): -0.97, (0, 2): -0.86, (0, 3): -0.18, (1, 0): 0.83, (1, 1): 4.1, (1, 2): 0.82, (1, 3): 1.5, (2, 0): -0.82, (2, 1): -0.62, (2, 2): 1.8, (2, 3): -0.31, (3, 0): -0.92, (3, 1): -1.3, (3, 2): -0.92, (3, 3): -0.53}[(min(above[j], 3), min(above[n - 1], 3))])
