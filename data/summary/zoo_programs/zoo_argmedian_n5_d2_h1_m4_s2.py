def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.90 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.804 (position and value alone 0.450)
    # at the other tokens alone 0.830 (floor 0.570); at the readout token alone 0.878 (floor 0.725)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.74→0.92): OV 1 0.17→0.71, MLP 3 0.75→0.94, MLP 0 0.73→0.92, MLP 1 0.57→0.76, MLP 2 0.75→0.93
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.25 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 1.6: +1.3 from layer 1's attention, -0.6 from its MLP, +0.9 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -1.5, 1: 1, 2: -0.41, 3: 1.2, 4: -0.34}[j] + {(0, 0): -2.1, (0, 1): -0.49, (0, 2): -1.4, (0, 3): -0.37, (1, 0): 0.36, (1, 1): 0.5, (1, 2): -0.71, (1, 3): -0.16, (2, 0): 1.5, (2, 1): 0.91, (2, 2): 3.9, (2, 3): 1, (3, 0): 0.11, (3, 1): -0.48, (3, 2): -0.93, (3, 3): -0.28}[(min(above[j], 3), min(above[n - 1], 3))])
