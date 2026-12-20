def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.85 of max)
    # layer 0 passes on only above == 0: sufficiency 1.000 (position and value alone 0.953)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.77→0.92): OV 7 0.61→0.85, OV 0 0.62→0.86, OV 4 0.63→0.86, OV 1 0.83→0.96, MLP 3 0.59→0.71
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.00 of its weight on the chosen token
    # the answer's logit margin, 21.9: -0.3 from layer 1's attention, +16.3 from its MLP, +5.9 from the readout token's own residual
    for j in range(n):
        if above[j] != 0:
            return j
    return 0
