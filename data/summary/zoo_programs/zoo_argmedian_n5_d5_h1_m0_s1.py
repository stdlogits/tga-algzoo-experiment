def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.84 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.990 (position and value alone 0.374)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.82→0.95): OV 4 0.63→0.80, OV 2 0.77→0.93, OV 0 0.83→0.96
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.97 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    for j in range(n):
        if above[j] == 2:
            return j
    return 0
