def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.84 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.996 (position and value alone 0.434)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.72→0.92): MLP 0 0.45→0.88, MLP 2 0.44→0.76, MLP 1 0.64→0.89, OV 3 0.80→0.96, OV 1 0.80→0.94
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.92 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 14.6: +14.4 from layer 1's attention, +2.8 from its MLP, -2.6 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
