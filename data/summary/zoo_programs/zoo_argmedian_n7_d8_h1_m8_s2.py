def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.86 of max)
    # layer 0 passes on only above == 3: sufficiency 0.990 (position and value alone 0.251)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.59→0.90): MLP 7 0.36→0.90, MLP 4 0.52→0.88, MLP 2 0.54→0.90, MLP 5 0.57→0.90, MLP 0 0.60→0.90
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.84 of its weight on the chosen token; its value votes for its own position (89% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.25 attention on itself)
    # the answer's logit margin, 12.9: +10.1 from layer 1's attention, +0.3 from its MLP, +2.5 from the readout token's own residual
    for j in range(n):
        if above[j] == 3:
            return j
    return 0
