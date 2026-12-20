def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.95 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.723 (position and value alone 0.492; with avg too, 0.764)
    # at the other tokens alone 0.779 (floor 0.627); at the readout token alone 0.867 (floor 0.711)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.56→0.69): OV 0 0.38→0.72
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.22 of its weight on the chosen token; its value votes for its own position (62% of attention's margin)
    # the answer's logit margin, 1.4: +1.0 from layer 1's attention, +0.5 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 1.6, 1: -0.13, 2: 0.85, 3: 0.81, 4: -3.1}[j] + {(0, 0): 3.9, (0, 1): -1.1, (0, 2): -1.1, (0, 3): -0.012, (1, 0): -0.11, (1, 1): 5.6, (1, 2): 0.011, (1, 3): 0.75, (2, 0): -1, (2, 1): -1.3, (2, 2): 3, (2, 3): -0.044, (3, 0): -1.5, (3, 1): -1.7, (3, 2): -1, (3, 3): -0.38}[(min(above[j], 3), min(above[n - 1], 3))])
