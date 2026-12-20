def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.74 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.992 (position and value alone 0.394)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.56→0.76): MLP 7 0.37→0.81, MLP 2 0.51→0.86, MLP 3 0.58→0.82, OV 7 0.19→0.42, OV 0 0.21→0.44
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.98 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 15.6: +15.1 from layer 1's attention, +1.0 from its MLP, -0.5 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
