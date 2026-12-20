def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.81 of max)
    # layer 0 passes on only min(above, 4): sufficiency 0.662 (position and value alone 0.616; with x_plus7 too, 0.710)
    # at the other tokens alone 0.819 (floor 0.760); at the readout token alone 0.834 (floor 0.810)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.93→0.94): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.11 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 5% of attention's margin)
    # the answer's logit margin, 1.0: +0.5 from layer 1's attention, +0.5 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 3.5, 1: -3.5, 2: -3.5, 3: 4.1, 4: -3.5, 5: -3.5, 6: 5.3, 7: 0.95}[j] + {0: -0.58, 1: -0.54, 2: -0.54, 3: 1.7, 4: -0.56, 5: -0.54, 6: -0.2, 7: 2.6}[j] * x[j] + {(0, 0): 6.5, (0, 1): 1.3, (0, 2): 0.37, (0, 3): 0.5, (0, 4): 0.79, (1, 0): 1.7, (1, 1): 5, (1, 2): 0.86, (1, 3): 1, (1, 4): 1.4, (2, 0): 0.41, (2, 1): 0.18, (2, 2): 2.9, (2, 3): 0.15, (2, 4): 0.4, (3, 0): 0.63, (3, 1): -0.6, (3, 2): -0.64, (3, 3): 1.1, (3, 4): -0.54, (4, 0): -2.4, (4, 1): -1.5, (4, 2): -0.91, (4, 3): -0.73, (4, 4): -0.63}[(min(above[j], 4), min(above[n - 1], 4))])
