def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.94 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.924 (position and value alone 0.655)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.69→0.90): OV 0 0.36→0.76, MLP 1 0.63→0.91, OV 1 0.69→0.89, MLP 0 0.84→0.95
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.26 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 4.6: +3.1 from layer 1's attention, +0.0 from its MLP, +1.5 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -3, 1: 1, 2: 2.4, 3: -0.38}[j] + {(0, 0): -0.13, (0, 1): -1.3, (0, 2): -0.82, (1, 0): 2.1, (1, 1): 4.5, (1, 2): 2.2, (2, 0): -1, (2, 1): -1.7, (2, 2): -0.78}[(min(above[j], 2), min(above[n - 1], 2))])
