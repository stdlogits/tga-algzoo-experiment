def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.88 of max)
    # layer 0 passes on only min(above, 4): sufficiency 0.917 (position and value alone 0.304)
    # at the other tokens alone 0.919 (floor 0.382); at the readout token alone 0.973 (floor 0.859)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.90→0.96): OV 4 0.60→0.82
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.28 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    for j in range(n):
        if above[j] == 3:
            return j
    return 0
