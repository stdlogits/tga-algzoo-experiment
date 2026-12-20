def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.83 of max)
    # layer 0 passes on only above == 1: sufficiency 0.999 (position and value alone 0.443)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.48→0.76): MLP 7 0.20→0.68, MLP 3 0.26→0.67, MLP 0 0.27→0.67, MLP 6 0.27→0.67, MLP 1 0.22→0.46
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.84 of its weight on the chosen token; its value votes for its own position (96% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.38 attention on itself)
    # the answer's logit margin, 16.5: +10.5 from layer 1's attention, +2.8 from its MLP, +3.2 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
