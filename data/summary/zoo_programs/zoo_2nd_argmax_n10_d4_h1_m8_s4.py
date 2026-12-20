def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.86 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.974 (position and value alone 0.352)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.86→0.94): MLP 2 0.44→0.86, OV 0 0.70→0.94, MLP 6 0.52→0.74, OV 2 0.58→0.76, OV 3 0.68→0.82
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.87 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # when that token is the readout token itself, it answers from its own state (0.07 attention on itself)
    # the answer's logit margin, 12.7: +19.6 from layer 1's attention, -7.7 from its MLP, +0.9 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
