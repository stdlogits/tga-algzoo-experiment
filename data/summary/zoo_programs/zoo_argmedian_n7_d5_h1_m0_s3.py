def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.82 of max)
    # layer 0 passes on only min(above, 4): sufficiency 0.824 (position and value alone 0.301)
    # at the other tokens alone 0.844 (floor 0.407); at the readout token alone 0.942 (floor 0.804)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.91→0.96): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.39 of its weight on the chosen token; its value votes for its own position (80% of attention's margin)
    # the answer's logit margin, 5.9: +5.4 from layer 1's attention, +0.6 from the readout token's own residual
    for j in range(n):
        if above[j] == 3:
            return j
    return 0
