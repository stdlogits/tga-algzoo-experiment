def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.83 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.993 (position and value alone 0.410)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.80→0.93): OV 3 0.78→0.96, OV 1 0.79→0.92
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.75 of its weight on the chosen token; its value votes for its own position (64% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.05 attention on itself)
    # the answer's logit margin, 14.1: +15.2 from layer 1's attention, -1.1 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
