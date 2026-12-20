def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.82 of max)
    # layer 0 passes on only above == 1: sufficiency 0.999 (position and value alone 0.419)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.51→0.77): MLP 1 0.27→0.77, MLP 2 0.27→0.77, MLP 0 0.41→0.70, MLP 5 0.55→0.81, MLP 6 0.63→0.86
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.97 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 17.0: +14.4 from layer 1's attention, +0.3 from its MLP, +2.3 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
