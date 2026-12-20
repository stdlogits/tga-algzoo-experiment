def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.85 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.990 (position and value alone 0.381)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.81→0.94): OV 3 0.75→0.91, OV 0 0.81→0.95, OV 4 0.85→0.96
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.95 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 10.5: +11.1 from layer 1's attention, -0.6 from the readout token's own residual
    for j in range(n):
        if above[j] == 2:
            return j
    return 0
