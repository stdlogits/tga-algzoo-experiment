def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.86 of max)
    # layer 0 passes on only above == 1: sufficiency 0.891 (position and value alone 0.489; with top_other_cmp too, 0.996)
    # at the other tokens alone 0.995 (floor 0.633); at the readout token alone 0.870 (floor 0.787): the readout token's own state carries more than above == 1
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.56→0.88): MLP 3 0.26→0.78, MLP 2 0.42→0.87, MLP 1 0.50→0.84, OV 3 0.75→0.95, OV 1 0.72→0.91
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.86 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # when that token is the readout token itself, it answers from its own state (0.47 attention on itself)
    # the answer's logit margin, 13.5: +7.4 from layer 1's attention, +4.6 from its MLP, +1.5 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
