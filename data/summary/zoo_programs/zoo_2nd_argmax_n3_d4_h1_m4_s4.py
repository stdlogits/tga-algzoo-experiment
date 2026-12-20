def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.79 of max)
    # layer 0 passes on above: sufficiency 0.999 (position and value alone 0.592)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.55→0.86): MLP 0 0.22→0.65, MLP 2 0.44→0.85, MLP 1 0.43→0.82, MLP 3 0.42→0.81
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.66 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # when that token is the readout token itself, it answers from its own state (0.00 attention on itself)
    # the answer's logit margin, 14.0: +4.6 from layer 1's attention, +9.0 from its MLP, +0.4 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
