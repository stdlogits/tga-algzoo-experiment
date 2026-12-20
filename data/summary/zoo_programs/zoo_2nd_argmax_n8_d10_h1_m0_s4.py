def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.80 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.990 (position and value alone 0.338)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.92→0.97): OV 2 0.64→0.76, OV 5 0.74→0.85, OV 9 0.87→0.97
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.14 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    # the answer's logit margin, 19.3: +17.8 from layer 1's attention, +1.5 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
