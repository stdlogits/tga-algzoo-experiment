def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.84 of max)
    # layer 0 passes on only above == 2: sufficiency 0.997 (position and value alone 0.308)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.54→0.86): MLP 2 0.40→0.88, MLP 7 0.41→0.88, MLP 0 0.46→0.90, MLP 6 0.36→0.77, MLP 5 0.43→0.77
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.79 of its weight on the chosen token; its value votes for its own position (90% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.06 attention on itself)
    # the answer's logit margin, 15.6: +10.0 from layer 1's attention, +2.7 from its MLP, +2.9 from the readout token's own residual
    for j in range(n):
        if above[j] == 2:
            return j
    return 0
