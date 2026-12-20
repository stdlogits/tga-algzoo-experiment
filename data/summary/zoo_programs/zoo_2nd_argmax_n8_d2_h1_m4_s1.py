def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.87 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.758 (position and value alone 0.511; with top_other too, 0.775)
    # at the other tokens alone 0.803 (floor 0.595); at the readout token alone 0.879 (floor 0.793)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.67→0.82): OV 0 0.49→0.73, MLP 0 0.72→0.85, MLP 2 0.74→0.87
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.18 of its weight on the chosen token
    # the answer's logit margin, 0.9: -0.2 from layer 1's attention, +0.9 from its MLP, +0.2 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 3.8, 1: -4.5, 2: 1.8, 3: 2.1, 4: 3.8, 5: -4.5, 6: -4.5, 7: 1.9}[j] + {0: 0.25, 1: -0.34, 2: -0.041, 3: -0.051, 4: 0.12, 5: -0.35, 6: -0.33, 7: 1.1}[j] * x[j] + {(0, 0): -0.37, (0, 1): -0.37, (0, 2): -0.23, (1, 0): 0.85, (1, 1): 3.6, (1, 2): 0.8, (2, 0): -0.088, (2, 1): -0.59, (2, 2): -0.2}[(min(above[j], 2), min(above[n - 1], 2))])
