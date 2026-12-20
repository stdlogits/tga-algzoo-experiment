def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.99 of max)
    # layer 0 passes on only above == 0: sufficiency 1.000 (position and value alone 0.827)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.49→0.69): OV 1 0.50→0.69
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.51 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # when that token is the readout token itself, it answers from its own state (0.48 attention on itself)
    # the answer's logit margin, 30.1: +23.0 from layer 1's attention, +6.1 from its MLP, +1.0 from the readout token's own residual
    for j in range(n):
        if above[j] != 0:
            return j
    return 0
