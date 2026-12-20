def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.93 of max)
    # layer 0 passes on only above == 5: sufficiency 0.905 (position and value alone 0.125)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.69→0.90): OV 2 0.39→0.73, MLP 2 0.49→0.79, MLP 0 0.67→0.91, OV 3 0.68→0.89, MLP 1 0.73→0.94
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.85 of its weight on the chosen token; its value votes for its own position (100% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.04 attention on itself)
    # the answer's logit margin, 7.5: +1.1 from layer 1's attention, +6.3 from its MLP, +0.0 from the readout token's own residual
    for j in range(n):
        if above[j] == 5:
            return j
    return 0
