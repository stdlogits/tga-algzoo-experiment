def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.79 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.367 (position and value alone 0.290; with x_plus1 too, 0.483)
    # at the other tokens alone 0.544 (floor 0.466); at the readout token alone 0.324 (floor 0.335)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.74→0.79): OV 3 0.59→0.72
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.25 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 28% of attention's margin)
    # the answer's logit margin, 7.7: +7.2 from layer 1's attention, +0.5 from the readout token's own residual
    for j in range(n):
        if above[j] == 2:
            return j
    return 0
