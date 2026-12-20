def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.85 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.976 (position and value alone 0.351)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.76→0.84): OV 1 0.71→0.94
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.97 of its weight on the chosen token; its value votes for its own position (100% of attention's margin)
    # the answer's logit margin, 14.5: +15.8 from layer 1's attention, +0.6 from its MLP, -1.9 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
