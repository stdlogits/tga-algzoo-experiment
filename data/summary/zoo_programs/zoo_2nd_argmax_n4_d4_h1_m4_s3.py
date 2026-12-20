def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.84 of max)
    # layer 0 passes on only above == 1: sufficiency 0.965 (position and value alone 0.452; with top_other_cmp too, 0.998)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.49→0.82): MLP 0 0.36→0.88, MLP 3 0.28→0.71, MLP 2 0.60→0.94, MLP 1 0.31→0.59, OV 3 0.79→0.96
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.82 of its weight on the chosen token; its value votes for its own position (87% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.31 attention on itself)
    # the answer's logit margin, 15.0: +8.2 from layer 1's attention, +4.0 from its MLP, +2.7 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
