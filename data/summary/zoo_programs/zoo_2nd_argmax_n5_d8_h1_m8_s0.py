def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.78 of max)
    # layer 0 passes on only above == 1: sufficiency 0.991 (position and value alone 0.414)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.60→0.82): MLP 6 0.41→0.81, MLP 4 0.44→0.82, MLP 7 0.41→0.79, MLP 1 0.53→0.90, OV 4 0.68→0.92
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.98 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 16.5: +14.9 from layer 1's attention, -0.2 from its MLP, +1.7 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
