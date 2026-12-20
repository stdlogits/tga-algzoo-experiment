def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.81 of max)
    # layer 0 passes on only above == 1: sufficiency 0.995 (position and value alone 0.361)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.69→0.90): MLP 4 0.33→0.71, MLP 3 0.49→0.84, MLP 7 0.46→0.80, MLP 1 0.49→0.79, MLP 5 0.50→0.79
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.25 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 12% of attention's margin)
    # the answer's logit margin, 20.0: +13.7 from layer 1's attention, +3.6 from its MLP, +2.7 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
