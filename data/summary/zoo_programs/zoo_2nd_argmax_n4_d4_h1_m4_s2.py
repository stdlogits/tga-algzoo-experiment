def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.85 of max)
    # layer 0 passes on only above == 1: sufficiency 0.998 (position and value alone 0.392)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.63→0.90): MLP 0 0.32→0.83, MLP 2 0.58→0.90, MLP 1 0.60→0.86, OV 2 0.79→0.96, OV 3 0.77→0.93
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.76 of its weight on the chosen token; its value votes for its own position (99% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.09 attention on itself)
    # the answer's logit margin, 14.4: +8.9 from layer 1's attention, +3.8 from its MLP, +1.7 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
