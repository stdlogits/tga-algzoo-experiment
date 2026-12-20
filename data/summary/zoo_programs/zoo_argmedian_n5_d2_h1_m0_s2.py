def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.93 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.761 (position and value alone 0.461; with avg too, 0.779)
    # at the other tokens alone 0.788 (floor 0.528); at the readout token alone 0.894 (floor 0.725)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.83→0.94): OV 0 0.80→0.93
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.26 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 2.1: +0.6 from layer 1's attention, +1.5 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -1, 1: 0.85, 2: -0.09, 3: 1.1, 4: -0.89}[j] + {0: 0, 1: -0.027, 2: 0.16, 3: 0.058, 4: 0.18}[j] * x[j] + {(0, 0): -3.6, (0, 1): -0.52, (0, 2): -1.5, (0, 3): -0.4, (1, 0): 0.77, (1, 1): 0.63, (1, 2): -0.72, (1, 3): -0.091, (2, 0): 1.7, (2, 1): 0.72, (2, 2): 4.4, (2, 3): 0.92, (3, 0): 0.57, (3, 1): -0.43, (3, 2): -1.2, (3, 3): -0.23}[(min(above[j], 3), min(above[n - 1], 3))])
