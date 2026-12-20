def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.84 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.949 (position and value alone 0.431)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.58→0.83): OV 4 0.31→0.75, OV 2 0.67→0.88
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.17 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    # the answer's logit margin, 13.4: +10.0 from layer 1's attention, +3.5 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
