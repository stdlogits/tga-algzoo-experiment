def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.84 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.978 (position and value alone 0.395)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.86→0.96): OV 1 0.79→0.96
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.57 of its weight on the chosen token; its value votes for its own position (89% of attention's margin)
    # the answer's logit margin, 12.8: +11.2 from layer 1's attention, +1.6 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
