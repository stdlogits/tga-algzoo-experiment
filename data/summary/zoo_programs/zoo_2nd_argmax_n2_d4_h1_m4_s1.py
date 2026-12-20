def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.68 of max)
    # layer 0 passes on only above == 0: sufficiency 1.000 (position and value alone 0.946)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.39→0.67): MLP 2 0.34→0.78, OV 2 0.24→0.55, MLP 0 0.44→0.68, OV 3 0.56→0.77, OV 0 0.66→0.85
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.69 of its weight on the chosen token; its value votes for its own position (90% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.39 attention on itself)
    # the answer's logit margin, 24.7: +9.8 from layer 1's attention, +5.8 from its MLP, +9.1 from the readout token's own residual
    for j in range(n):
        if above[j] != 0:
            return j
    return 0
