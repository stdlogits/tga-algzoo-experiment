def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.84 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.975 (position and value alone 0.368)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.92→0.97): OV 0 0.46→0.57
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.06 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
