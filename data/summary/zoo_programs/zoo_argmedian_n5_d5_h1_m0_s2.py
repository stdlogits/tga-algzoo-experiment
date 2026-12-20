def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.86 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.951 (position and value alone 0.363)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.82→0.94): OV 2 0.71→0.93, OV 3 0.85→0.96
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.30 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 16% of attention's margin)
    # the answer's logit margin, 9.6: +8.4 from layer 1's attention, +1.2 from the readout token's own residual
    for j in range(n):
        if above[j] == 2:
            return j
    return 0
