def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.90 of max)
    # layer 0 passes on only min(above, 4): sufficiency 0.928 (position and value alone 0.300)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.79→0.93): OV 0 0.73→0.91, OV 1 0.78→0.94, OV 4 0.85→0.95
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.61 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 8.0: +5.3 from layer 1's attention, +2.6 from the readout token's own residual
    for j in range(n):
        if above[j] == 3:
            return j
    return 0
