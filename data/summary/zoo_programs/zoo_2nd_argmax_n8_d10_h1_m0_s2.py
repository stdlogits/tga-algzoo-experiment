def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.81 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.992 (position and value alone 0.354)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.92→0.97): OV 5 0.82→0.96, OV 9 0.86→0.98
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.16 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 32% of attention's margin)
    # the answer's logit margin, 18.6: +17.7 from layer 1's attention, +0.9 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
