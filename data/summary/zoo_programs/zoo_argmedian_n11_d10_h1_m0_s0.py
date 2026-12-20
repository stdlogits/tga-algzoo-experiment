def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.87 of max)
    # layer 0 passes on only min(above, 6): sufficiency 0.947 (position and value alone 0.219)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.82→0.92): OV 6 0.72→0.89, OV 8 0.81→0.93, OV 3 0.84→0.96
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.18 of its weight on the chosen token; its value votes for its own position (84% of attention's margin)
    for j in range(n):
        if above[j] == 5:
            return j
    return 0
