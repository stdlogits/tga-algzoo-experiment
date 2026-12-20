def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.94 of max)
    # layer 0 passes on above_before: sufficiency 0.634 (position and value alone 0.529; with avg too, 0.763)
    # at the other tokens alone 0.649 (floor 0.560); at the readout token alone 0.880 (floor 0.823)
    # units that carry it (R² from position and value → with above_before; all of layer 0's units 0.70→0.78): OV 0 0.61→0.72
    above_before = [0] * n
    for i in range(n):
        for k in range(n):
            if k < i and x[k] > x[i]:
                above_before[i] += 1

    # layer 1 · readout attention: 0.25 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 42% of attention's margin)
    # the answer's logit margin, 1.5: +2.7 from layer 1's attention, -1.1 from the readout token's own residual
    return max(range(n), key=lambda j: -0.67 * (x[j] > x[n - 1]) + {0: 2.5, 1: -0.16, 2: -6, 3: 1.8, 4: 1.8}[j] + {0: 0.22, 1: 1, 2: -0.2, 3: -0.39, 4: -0.47}[j] * x[j] + {0: -0.24, 1: -0.46, 2: 1.2, 3: 0.93, 4: 0.22}[above_before[j]] * x[j] + {(0, 0): -0.079, (0, 1): 0.094, (0, 2): 0.32, (0, 3): -0.76, (0, 4): -1.5, (1, 0): 1.7, (1, 1): 0.58, (1, 2): 0.76, (1, 3): -0.26, (1, 4): 0.087, (2, 0): -0.84, (2, 1): -0.6, (2, 2): 0.12, (2, 3): 3.6, (2, 4): 4.3, (3, 0): -4.4, (3, 1): -3.9, (3, 2): -6.6, (3, 3): -0.32, (3, 4): -0.096, (4, 0): 0, (4, 1): 0, (4, 2): 0, (4, 3): 0, (4, 4): 0.38}[(above_before[j], above_before[n - 1])])
