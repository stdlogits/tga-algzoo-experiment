def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.84 of max)
    # layer 0 passes on only above == 2: sufficiency 0.997 (position and value alone 0.289)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.53→0.83): MLP 7 0.13→0.52, MLP 0 0.13→0.51, MLP 3 0.44→0.81, MLP 1 0.45→0.82, MLP 5 0.46→0.82
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.79 of its weight on the chosen token; its value votes for its own position (97% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.02 attention on itself)
    # the answer's logit margin, 13.9: +9.6 from layer 1's attention, +1.9 from its MLP, +2.4 from the readout token's own residual
    for j in range(n):
        if above[j] == 2:
            return j
    return 0
