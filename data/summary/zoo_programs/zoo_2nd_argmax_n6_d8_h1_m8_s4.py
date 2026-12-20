def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.81 of max)
    # layer 0 passes on only above == 1: sufficiency 0.998 (position and value alone 0.364)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.58→0.86): MLP 4 0.34→0.87, MLP 6 0.54→0.82, MLP 5 0.54→0.82, MLP 1 0.51→0.76, OV 7 0.71→0.93
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.83 of its weight on the chosen token; its value votes for its own position (95% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.12 attention on itself)
    # the answer's logit margin, 15.4: +11.8 from layer 1's attention, +1.3 from its MLP, +2.2 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
