def second_argmax_n6(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.76 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.991 (position and value alone 0.391)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.70→0.85): MLP 1 0.38→0.79, OV 3 0.75→0.94, OV 7 0.47→0.65, OV 4 0.78→0.94, MLP 2 0.84→0.96
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.95 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 16.6: +15.6 from layer 1's attention, -0.2 from its MLP, +1.2 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
