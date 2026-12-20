def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.66 of max)
    # layer 0 passes on only above == 0: sufficiency 1.000 (position and value alone 0.944)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.15→0.43): OV 6 0.14→0.47, OV 1 0.13→0.46, OV 5 0.14→0.47, OV 7 0.14→0.46, OV 0 0.19→0.43
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.54 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 8% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.09 attention on itself)
    # the answer's logit margin, 31.9: +4.2 from layer 1's attention, +22.7 from its MLP, +5.0 from the readout token's own residual
    for j in range(n):
        if above[j] != 0:
            return j
    return 0
