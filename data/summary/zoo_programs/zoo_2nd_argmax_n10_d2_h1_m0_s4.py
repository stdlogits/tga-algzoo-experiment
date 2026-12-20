def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.93 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.656 (position and value alone 0.489; with top_other too, 0.736)
    # at the other tokens alone 0.736 (floor 0.569); at the readout token alone 0.828 (floor 0.754)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.67→0.87): OV 0 0.42→0.78
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.25 of its weight on the chosen token
    # the answer's logit margin, 0.9: -0.2 from layer 1's attention, +1.1 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 2.2, 1: -4.7, 2: 2.9, 3: -4.7, 4: 3.1, 5: 2.9, 6: -0.06, 7: 2.9, 8: -4.7, 9: 0.22}[j] + {0: -0.26, 1: -0.26, 2: 0.22, 3: -0.28, 4: 0.099, 5: -0.14, 6: 0.012, 7: 0.11, 8: -0.28, 9: 0.35}[j] * x[j] + {(0, 0): 3, (0, 1): -0.79, (0, 2): -0.3, (0, 3): 0.063, (1, 0): 0.27, (1, 1): 5.3, (1, 2): 0.35, (1, 3): 0.65, (2, 0): -0.35, (2, 1): -0.085, (2, 2): 2.8, (2, 3): 0.05, (3, 0): -0.44, (3, 1): -0.67, (3, 2): -0.43, (3, 3): -0.2}[(min(above[j], 3), min(above[n - 1], 3))])
