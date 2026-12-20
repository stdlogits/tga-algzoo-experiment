def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.83 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.933 (position and value alone 0.357; with top_other too, 0.955)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.74→0.85): OV 4 0.29→0.45, OV 3 0.73→0.85
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.95 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 13.1: +12.1 from layer 1's attention, +1.0 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
