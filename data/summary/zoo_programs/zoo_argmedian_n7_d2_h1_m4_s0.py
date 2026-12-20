def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.96 of max)
    # layer 0 passes on only min(above, 4): sufficiency 0.715 (position and value alone 0.593; with avg too, 0.790)
    # at the other tokens alone 0.718 (floor 0.583); at the readout token alone 0.837 (floor 0.690)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.85→0.95): OV 1 0.36→0.74, OV 0 0.44→0.76, MLP 2 0.79→0.94, MLP 0 0.80→0.92, MLP 3 0.85→0.95
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.14 of its weight on the chosen token
    # the answer's logit margin, 1.7: -0.7 from layer 1's attention, +4.8 from its MLP, -2.4 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -5.5, 1: 0.92, 2: 1.8, 3: -0.61, 4: 0.52, 5: 2.7, 6: 0.17}[j] + {(0, 0): -3.8, (0, 1): 0.14, (0, 2): -0.18, (0, 3): -0.84, (0, 4): 0, (1, 0): 0.62, (1, 1): -1.3, (1, 2): -0.31, (1, 3): -0.76, (1, 4): 0.012, (2, 0): 0.66, (2, 1): 0.21, (2, 2): 0.92, (2, 3): -0.62, (2, 4): 0, (3, 0): 0.69, (3, 1): 0.3, (3, 2): -0.066, (3, 3): 5.6, (3, 4): 0.039, (4, 0): 0.64, (4, 1): 0.24, (4, 2): -0.13, (4, 3): -1.2, (4, 4): -0.022}[(min(above[j], 4), min(above[n - 1], 4))])
