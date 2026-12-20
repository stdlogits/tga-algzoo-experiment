def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.84 of max)
    # layer 0 passes on only above == 2: sufficiency 0.997 (position and value alone 0.347)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.62→0.89): MLP 1 0.48→0.87, MLP 3 0.48→0.87, MLP 5 0.52→0.88, MLP 6 0.53→0.88, MLP 2 0.54→0.88
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.79 of its weight on the chosen token; its value votes for its own position (92% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.06 attention on itself)
    # the answer's logit margin, 14.7: +10.8 from layer 1's attention, +2.2 from its MLP, +1.7 from the readout token's own residual
    for j in range(n):
        if above[j] == 2:
            return j
    return 0
