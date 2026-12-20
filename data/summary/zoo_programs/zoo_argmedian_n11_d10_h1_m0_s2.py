def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.85 of max)
    # layer 0 passes on only min(above, 6): sufficiency 0.955 (position and value alone 0.236)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.88→0.96): OV 6 0.73→0.91, OV 0 0.81→0.94, OV 9 0.81→0.94
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.41 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 9.6: +9.1 from layer 1's attention, +0.5 from the readout token's own residual
    for j in range(n):
        if above[j] == 5:
            return j
    return 0
