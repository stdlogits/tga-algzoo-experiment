def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.83 of max)
    # layer 0 passes on only above == 1: sufficiency 0.997 (position and value alone 0.422)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.55→0.87): MLP 2 0.49→0.90, MLP 1 0.52→0.88, MLP 3 0.42→0.71, OV 2 0.60→0.82, OV 0 0.82→0.96
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.96 of its weight on the chosen token; its value votes for its own position (99% of attention's margin)
    # the answer's logit margin, 13.8: +8.3 from layer 1's attention, +2.9 from its MLP, +2.7 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
