def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.87 of max)
    # layer 0 passes on only min(above, 4): sufficiency 0.946 (position and value alone 0.303)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.76→0.89): OV 0 0.76→0.92, OV 1 0.76→0.92
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.46 of its weight on the chosen token; its value votes for its own position (100% of attention's margin)
    for j in range(n):
        if above[j] == 3:
            return j
    return 0
