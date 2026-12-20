def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.85 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.951 (position and value alone 0.348)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.88→0.96): OV 0 0.84→0.97
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.16 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 29% of attention's margin)
    # the answer's logit margin, 8.8: +9.6 from layer 1's attention, -0.8 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
