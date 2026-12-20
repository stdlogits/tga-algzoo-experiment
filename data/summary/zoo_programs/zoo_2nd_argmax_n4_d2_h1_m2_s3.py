def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.98 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.938 (position and value alone 0.614)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.41→0.73): MLP 1 0.40→0.74, OV 1 0.40→0.74, OV 0 0.42→0.73, MLP 0 0.49→0.74
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.28 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 4.0: +3.1 from layer 1's attention, +0.8 from its MLP, +0.0 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 3.9, 1: 1.9, 2: -6.9, 3: 1.1}[j] + {(0, 0): -0.36, (0, 1): -1.5, (0, 2): -1.1, (1, 0): 2.8, (1, 1): 4.5, (1, 2): 3, (2, 0): -1.3, (2, 1): -1.6, (2, 2): -1.1}[(min(above[j], 2), min(above[n - 1], 2))])
