def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.76 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.968 (position and value alone 0.326)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.72→0.84): OV 4 0.66→0.82, OV 2 0.66→0.82, OV 8 0.66→0.82, OV 7 0.58→0.73, OV 6 0.59→0.73
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.97 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
