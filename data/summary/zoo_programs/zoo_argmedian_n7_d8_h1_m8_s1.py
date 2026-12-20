def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.87 of max)
    # layer 0 passes on only above == 3: sufficiency 0.986 (position and value alone 0.280)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.64→0.90): MLP 3 0.44→0.82, MLP 4 0.48→0.83, MLP 6 0.53→0.87, MLP 5 0.56→0.90, OV 7 0.50→0.79
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.79 of its weight on the chosen token; its value votes for its own position (93% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.02 attention on itself)
    # the answer's logit margin, 14.1: +10.5 from layer 1's attention, +1.3 from its MLP, +2.3 from the readout token's own residual
    for j in range(n):
        if above[j] == 3:
            return j
    return 0
