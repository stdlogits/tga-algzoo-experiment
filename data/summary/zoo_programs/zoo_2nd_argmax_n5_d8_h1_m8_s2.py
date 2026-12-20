def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.82 of max)
    # layer 0 passes on only above == 1: sufficiency 0.999 (position and value alone 0.129)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.59→0.83): MLP 0 0.49→0.89, MLP 6 0.42→0.76, MLP 7 0.43→0.76, MLP 2 0.56→0.88, MLP 4 0.54→0.84
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.98 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 18.4: +15.2 from layer 1's attention, +0.8 from its MLP, +2.5 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
