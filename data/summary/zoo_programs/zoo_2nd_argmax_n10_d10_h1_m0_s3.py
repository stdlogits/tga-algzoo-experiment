def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.69 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.945 (position and value alone 0.310; with top too, 0.962)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.56→0.70): OV 9 0.25→0.44, OV 2 0.28→0.46, OV 7 0.79→0.95, OV 6 0.81→0.96, OV 1 0.81→0.94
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
