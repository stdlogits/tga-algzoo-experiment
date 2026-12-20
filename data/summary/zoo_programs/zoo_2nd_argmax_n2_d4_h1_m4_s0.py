def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.87 of max)
    # layer 0 passes on only above == 0: sufficiency 1.000 (position and value alone 0.944)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.37→0.59): OV 3 0.09→0.40, OV 0 0.27→0.51, OV 1 0.42→0.63, MLP 0 0.75→0.90
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.50 of its weight on the chosen token; its value votes for its own position (61% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.00 attention on itself)
    # the answer's logit margin, 24.9: +13.0 from layer 1's attention, +4.5 from its MLP, +7.3 from the readout token's own residual
    for j in range(n):
        if above[j] != 0:
            return j
    return 0
