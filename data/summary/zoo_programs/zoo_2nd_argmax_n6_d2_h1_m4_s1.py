def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.92 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.738 (position and value alone 0.593; with avg_above too, 0.825)
    # at the other tokens alone 0.924 (floor 0.771); at the readout token alone 0.772 (floor 0.638)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.64→0.87): OV 0 0.57→0.84, MLP 2 0.69→0.93, MLP 0 0.64→0.87, MLP 1 0.64→0.87, OV 1 0.72→0.93
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.25 of its weight on the chosen token
    # the answer's logit margin, 3.1: -3.4 from layer 1's attention, +0.9 from its MLP, +5.7 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 4.8, 1: 5.1, 2: -3.4, 3: -3.4, 4: -3.4, 5: 0.27}[j] + {0: -0.34, 1: 0.28, 2: -0.12, 3: -0.088, 4: -0.11, 5: 0.94}[j] * x[j] + {(0, 0): -0.89, (0, 1): -2.6, (0, 2): 0.05, (1, 0): 0.3, (1, 1): 8.5, (1, 2): 0.075, (2, 0): 0.17, (2, 1): -1.6, (2, 2): -0.051}[(min(above[j], 2), min(above[n - 1], 2))])
