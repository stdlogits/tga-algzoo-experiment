def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.82 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.991 (position and value alone 0.361)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.87→0.94): OV 4 0.78→0.95, OV 1 0.78→0.89, OV 2 0.77→0.88
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.97 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 14.4: +13.4 from layer 1's attention, +1.1 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
