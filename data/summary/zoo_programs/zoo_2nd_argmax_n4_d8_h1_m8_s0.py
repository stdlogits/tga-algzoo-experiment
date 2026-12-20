def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.80 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.997 (position and value alone 0.406)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.58→0.77): MLP 5 0.38→0.72, MLP 1 0.38→0.72, MLP 2 0.38→0.71, OV 3 0.04→0.29, OV 6 0.44→0.68
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.99 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 17.2: +16.2 from layer 1's attention, -0.4 from its MLP, +1.3 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
