def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.92 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.839 (position and value alone 0.642; with top_other too, 0.852)
    # at the other tokens alone 0.866 (floor 0.713); at the readout token alone 0.950 (floor 0.882)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.88→0.95): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.14 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 59% of attention's margin)
    # the answer's logit margin, 1.1: +0.9 from layer 1's attention, +0.2 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 4.8, 1: -0.44, 2: 0.21, 3: 3.6, 4: 4.7, 5: -3.8, 6: -3.8, 7: -3.8, 8: -3.8, 9: 2.5}[j] + {(0, 0): 10, (0, 1): -0.43, (0, 2): -0.083, (1, 0): -1.2, (1, 1): 5.5, (1, 2): 0.88, (2, 0): -1.2, (2, 1): -0.69, (2, 2): -0.26}[(min(above[j], 2), min(above[n - 1], 2))])
