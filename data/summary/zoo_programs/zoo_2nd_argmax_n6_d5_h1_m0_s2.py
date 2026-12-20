def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.84 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.863 (position and value alone 0.370)
    # at the other tokens alone 0.879 (floor 0.484); at the readout token alone 0.953 (floor 0.836)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.95→0.97): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.24 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 11.4: +6.3 from layer 1's attention, +5.1 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
