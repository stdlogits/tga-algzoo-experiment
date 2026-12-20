def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.93 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.904 (position and value alone 0.544; with top_other too, 0.916)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.75→0.92): OV 0 0.58→0.87
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.29 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 20% of attention's margin)
    # the answer's logit margin, 5.9: +5.3 from layer 1's attention, +0.6 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -4.5, 1: 3.8, 2: 1.6, 3: -0.95}[j] + {(0, 0): 0.75, (0, 1): -2.4, (0, 2): -0.011, (1, 0): -0.25, (1, 1): 7.5, (1, 2): 0.051, (2, 0): -0.27, (2, 1): -2.7, (2, 2): -0.024}[(min(above[j], 2), min(above[n - 1], 2))])
