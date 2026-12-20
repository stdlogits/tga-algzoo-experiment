def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.83 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.990 (position and value alone 0.357)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.64→0.83): OV 0 0.46→0.69, OV 2 0.70→0.93, OV 3 0.61→0.79, OV 1 0.80→0.95
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.98 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 11.5: +12.9 from layer 1's attention, -1.5 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
