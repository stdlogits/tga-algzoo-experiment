def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.94 of max)
    # layer 0 passes on above: sufficiency 0.649 (position and value alone 0.449; with avg too, 0.731)
    # at the other tokens alone 0.749 (floor 0.619); at the readout token alone 0.746 (floor 0.584)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.68→0.84): OV 0 0.55→0.78
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.26 of its weight on the chosen token; its value votes for its own position (68% of attention's margin)
    # the answer's logit margin, 1.0: +1.2 from layer 1's attention, -0.2 from the readout token's own residual
    return max(range(n), key=lambda j: -0.07 * x[j] ** 2 + {0: 0.39, 1: 0.38, 2: -0.19, 3: -0.23, 4: -0.35}[j] + {(0, 0): -2, (0, 1): -0.036, (0, 2): -0.98, (0, 3): -0.58, (0, 4): 0.65, (1, 0): 0.45, (1, 1): 0.23, (1, 2): -0.44, (1, 3): -0.19, (1, 4): 0.72, (2, 0): 0.96, (2, 1): 0.51, (2, 2): 3, (2, 3): 0.3, (2, 4): 0.93, (3, 0): 0.43, (3, 1): -0.2, (3, 2): -0.77, (3, 3): 0.54, (3, 4): 0.83, (4, 0): 0.15, (4, 1): -0.49, (4, 2): -0.78, (4, 3): -0.071, (4, 4): -3.1}[(above[j], above[n - 1])])
