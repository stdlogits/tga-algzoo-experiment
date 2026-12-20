def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.85 of max)
    # layer 0 passes on only above == 3: sufficiency 0.990 (position and value alone 0.296)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.62→0.89): MLP 1 0.57→0.92, MLP 7 0.62→0.93, MLP 6 0.57→0.87, MLP 5 0.57→0.87, OV 3 0.57→0.84
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.81 of its weight on the chosen token; its value votes for its own position (93% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.12 attention on itself)
    # the answer's logit margin, 11.9: +9.7 from layer 1's attention, +0.4 from its MLP, +1.8 from the readout token's own residual
    for j in range(n):
        if above[j] == 3:
            return j
    return 0
