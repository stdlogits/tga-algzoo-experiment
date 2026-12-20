def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.93 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.623 (position and value alone 0.352; with top_other too, 0.692)
    # at the other tokens alone 0.700 (floor 0.482); at the readout token alone 0.849 (floor 0.761)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.97→0.98): OV 1 0.73→0.87, MLP 2 0.80→0.93
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.17 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 31% of attention's margin)
    # the answer's logit margin, 1.1: +1.8 from layer 1's attention, -2.2 from its MLP, +1.5 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 5, 1: -3.6, 2: 4.4, 3: 4, 4: -3.6, 5: 4.4, 6: -3.6, 7: -3.6, 8: -3.6, 9: 0.38}[j] + {0: -0.14, 1: 0.25, 2: 0.36, 3: 0.045}[min(above[j], 3)] * x[j] + {(0, 0): 4.2, (0, 1): 0.16, (0, 2): -0.28, (0, 3): 0.53, (1, 0): 0.2, (1, 1): 7.2, (1, 2): 0.19, (1, 3): 0.54, (2, 0): -0.84, (2, 1): -1.5, (2, 2): 4, (2, 3): -0.31, (3, 0): -0.54, (3, 1): -0.88, (3, 2): -0.6, (3, 3): -0.2}[(min(above[j], 3), min(above[n - 1], 3))])
