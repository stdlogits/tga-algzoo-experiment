def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.87 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.949 (position and value alone 0.328)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.80→0.92): MLP 3 0.45→0.85, MLP 7 0.50→0.77, MLP 5 0.69→0.92, MLP 1 0.70→0.90, MLP 2 0.73→0.92
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.76 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # when that token is the readout token itself, it answers from its own state (0.03 attention on itself)
    # the answer's logit margin, 11.3: +6.6 from layer 1's attention, +5.1 from its MLP, -0.4 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
