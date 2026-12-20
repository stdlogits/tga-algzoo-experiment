def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.92 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.968 (position and value alone 0.747)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.55→0.90): MLP 2 0.23→0.68, MLP 1 0.45→0.85, MLP 0 0.56→0.92, OV 1 0.67→0.90, OV 0 0.68→0.91
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.20 of its weight on the chosen token
    # the answer's logit margin, 3.8: -1.7 from layer 1's attention, +1.6 from its MLP, +3.9 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 5.1, 1: -3.7, 2: -3.7, 3: 1.8, 4: 0.45}[j] + {(0, 0): -3.4, (0, 1): -0.22, (0, 2): -2.4, (0, 3): 0.099, (1, 0): 0.82, (1, 1): 0.23, (1, 2): -2.5, (1, 3): 0, (2, 0): 0.89, (2, 1): 0.093, (2, 2): 8.1, (2, 3): 0, (3, 0): 0.87, (3, 1): -0.054, (3, 2): -1.7, (3, 3): -0.059}[(min(above[j], 3), min(above[n - 1], 3))])
