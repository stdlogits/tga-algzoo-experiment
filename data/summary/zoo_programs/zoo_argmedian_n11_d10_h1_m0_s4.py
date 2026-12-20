def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.87 of max)
    # layer 0 passes on only min(above, 6): sufficiency 0.962 (position and value alone 0.247)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.85→0.95): OV 8 0.78→0.93, OV 4 0.81→0.94
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.87 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    for j in range(n):
        if above[j] == 5:
            return j
    return 0
