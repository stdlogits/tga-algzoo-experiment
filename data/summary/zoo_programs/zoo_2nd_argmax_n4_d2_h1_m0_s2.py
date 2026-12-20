def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.89 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.896 (position and value alone 0.655; with top_other too, 0.913)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.69→0.90): OV 0 0.62→0.87, OV 1 0.79→0.95
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.32 of its weight on the chosen token
    # the answer's logit margin, 8.5: -9.6 from layer 1's attention, +18.0 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -4.6, 1: 1.8, 2: 3.7, 3: -0.92}[j] + {(0, 0): 0.057, (0, 1): -2.7, (0, 2): -0.015, (1, 0): -0.015, (1, 1): 7.8, (1, 2): 0, (2, 0): -0.022, (2, 1): -2.7, (2, 2): 0.012}[(min(above[j], 2), min(above[n - 1], 2))])
