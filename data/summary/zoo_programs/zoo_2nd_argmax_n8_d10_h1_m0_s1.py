def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.81 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.993 (position and value alone 0.331)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.89→0.96): OV 6 0.84→0.96, OV 7 0.86→0.97
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.25 of its weight on the chosen token; its value votes for its own position (65% of attention's margin)
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
