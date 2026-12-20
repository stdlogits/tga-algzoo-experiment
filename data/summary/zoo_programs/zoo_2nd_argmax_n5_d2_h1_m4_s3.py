def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.91 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.747 (position and value alone 0.546; with top_other too, 0.814)
    # at the other tokens alone 0.782 (floor 0.595); at the readout token alone 0.875 (floor 0.718)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.97→0.99): OV 0 0.45→0.71, OV 1 0.67→0.86
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.22 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 25% of attention's margin)
    # the answer's logit margin, 2.4: +0.5 from layer 1's attention, +1.5 from its MLP, +0.3 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -5.6, 1: 1.8, 2: 2.8, 3: 0.43, 4: 0.57}[j] + {(0, 0): -0.096, (0, 1): -0.71, (0, 2): -0.36, (1, 0): 1.3, (1, 1): 4.3, (1, 2): 1.2, (2, 0): -0.42, (2, 1): -1.3, (2, 2): -0.38}[(min(above[j], 2), min(above[n - 1], 2))])
