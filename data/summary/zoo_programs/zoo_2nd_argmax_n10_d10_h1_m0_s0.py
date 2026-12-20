def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.81 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.970 (position and value alone 0.332)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.95→0.98): OV 0 0.82→0.93
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.10 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 18% of attention's margin)
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
