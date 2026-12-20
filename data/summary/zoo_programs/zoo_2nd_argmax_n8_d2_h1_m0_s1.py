def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.87 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.736 (position and value alone 0.526; with top_other too, 0.786)
    # at the other tokens alone 0.773 (floor 0.613); at the readout token alone 0.922 (floor 0.838)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.89→0.95): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.22 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 52% of attention's margin)
    # the answer's logit margin, 1.2: +1.9 from layer 1's attention, -0.7 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 3.2, 1: -4, 2: -4, 3: 0.13, 4: 4.4, 5: -4, 6: 4.3, 7: -0.085}[j] + {0: -0.16, 1: -0.39, 2: -0.39, 3: -0.45, 4: 0.055, 5: -0.39, 6: 0.072, 7: 0.45}[j] * x[j] + {(0, 0): 4.5, (0, 1): -0.84, (0, 2): -0.67, (0, 3): -0.13, (1, 0): 0.079, (1, 1): 6.4, (1, 2): 0.66, (1, 3): 1.1, (2, 0): -0.48, (2, 1): -0.61, (2, 2): 3.3, (2, 3): -0.031, (3, 0): -0.88, (3, 1): -1.1, (3, 2): -0.71, (3, 3): -0.28}[(min(above[j], 3), min(above[n - 1], 3))])
