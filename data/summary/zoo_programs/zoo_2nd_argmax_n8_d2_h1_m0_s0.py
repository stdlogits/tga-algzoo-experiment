def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.94 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.740 (position and value alone 0.558; with top_other too, 0.791)
    # at the other tokens alone 0.805 (floor 0.624); at the readout token alone 0.849 (floor 0.775)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.68→0.83): OV 1 0.42→0.75, OV 0 0.71→0.85
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.20 of its weight on the chosen token
    # the answer's logit margin, 0.8: -0.8 from layer 1's attention, +1.6 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 1.5, 1: 2.6, 2: 2.3, 3: 3.3, 4: -4.9, 5: -0.054, 6: -4.9, 7: 0.19}[j] + {0: -0.2, 1: 0.088, 2: 0.47, 3: 0.12}[min(above[j], 3)] * x[j] + {(0, 0): 4.3, (0, 1): -0.14, (0, 2): -0.18, (0, 3): 0.24, (1, 0): 0.22, (1, 1): 5.3, (1, 2): 0.45, (1, 3): 0.69, (2, 0): -0.53, (2, 1): -0.55, (2, 2): 2.3, (2, 3): -0.22, (3, 0): -0.86, (3, 1): -0.97, (3, 2): -0.55, (3, 3): -0.22}[(min(above[j], 3), min(above[n - 1], 3))])
