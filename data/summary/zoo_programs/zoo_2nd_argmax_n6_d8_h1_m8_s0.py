def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.78 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.991 (position and value alone 0.361)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.68→0.78): MLP 1 0.23→0.54, OV 1 0.39→0.61, OV 6 0.37→0.59, OV 4 0.44→0.64, OV 2 0.41→0.61
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.98 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 15.1: +14.7 from layer 1's attention, +0.0 from its MLP, +0.3 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
