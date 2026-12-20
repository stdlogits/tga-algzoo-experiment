def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.75 of max)
    # layer 0 passes on only above == 1: sufficiency 1.000 (position and value alone 0.417)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.50→0.83): MLP 2 0.31→0.86, MLP 4 0.19→0.64, MLP 0 0.38→0.83, MLP 7 0.24→0.65, MLP 1 0.22→0.61
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.69 of its weight on the chosen token; its value votes for its own position (86% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.08 attention on itself)
    # the answer's logit margin, 19.6: +10.5 from layer 1's attention, +4.5 from its MLP, +4.6 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
