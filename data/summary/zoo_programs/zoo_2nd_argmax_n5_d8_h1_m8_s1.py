def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.82 of max)
    # layer 0 passes on only above == 1: sufficiency 0.999 (position and value alone 0.409)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.58→0.82): MLP 1 0.32→0.76, MLP 7 0.32→0.77, MLP 2 0.32→0.76, MLP 4 0.69→0.94, MLP 6 0.48→0.73
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.87 of its weight on the chosen token; its value votes for its own position (99% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.44 attention on itself)
    # the answer's logit margin, 17.0: +11.2 from layer 1's attention, +2.0 from its MLP, +3.8 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
