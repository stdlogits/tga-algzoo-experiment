def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.77 of max)
    # layer 0 passes on above: sufficiency 0.932 (position and value alone 0.539)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.50→0.71): OV 0 0.41→0.69
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.33 of its weight on the chosen token; its value votes for its own position (95% of attention's margin)
    # the answer's logit margin, 4.9: +5.6 from layer 1's attention, -0.7 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
