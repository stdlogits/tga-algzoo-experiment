def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.97 of max)
    # layer 0 passes on only min(above, 4): sufficiency 0.670 (position and value alone 0.555; with avg too, 0.789)
    # at the other tokens alone 0.742 (floor 0.539); at the readout token alone 0.764 (floor 0.600)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.56→0.85): OV 0 0.26→0.72, OV 1 0.35→0.73, MLP 2 0.51→0.83, MLP 0 0.66→0.92, MLP 1 0.66→0.91
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.14 of its weight on the chosen token
    # the answer's logit margin, 1.9: -3.3 from layer 1's attention, +0.5 from its MLP, +4.7 from the readout token's own residual
    return max(range(n), key=lambda j: 0.078 * (x[j] > x[n - 1]) + {0: 3.3, 1: 3.4, 2: -2.7, 3: 3.4, 4: -4.4, 5: -4.4, 6: 1.4}[j] + {0: -0.29, 1: 0, 2: -0.54, 3: 0.16, 4: -0.055, 5: -0.04, 6: 0.63}[j] * x[j] + {(0, 0): -5.7, (0, 1): 0.68, (0, 2): 0.12, (0, 3): -0.88, (0, 4): 0.023, (1, 0): 0.92, (1, 1): -3.7, (1, 2): -0.04, (1, 3): -1, (1, 4): -0.051, (2, 0): 0.97, (2, 1): 0.72, (2, 2): 0.27, (2, 3): -0.82, (2, 4): 0, (3, 0): 1, (3, 1): 0.67, (3, 2): -0.042, (3, 3): 6, (3, 4): 0.042, (4, 0): 0.98, (4, 1): 0.57, (4, 2): -0.11, (4, 3): -1.2, (4, 4): 0}[(min(above[j], 4), min(above[n - 1], 4))])
