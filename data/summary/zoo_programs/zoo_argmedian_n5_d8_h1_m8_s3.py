def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.85 of max)
    # layer 0 passes on only above == 2: sufficiency 0.997 (position and value alone 0.308)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.57→0.87): MLP 1 0.30→0.76, MLP 3 0.31→0.75, MLP 2 0.33→0.77, MLP 4 0.45→0.88, MLP 6 0.35→0.73
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.78 of its weight on the chosen token; its value votes for its own position (89% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.04 attention on itself)
    # the answer's logit margin, 15.3: +11.3 from layer 1's attention, +1.8 from its MLP, +2.2 from the readout token's own residual
    for j in range(n):
        if above[j] == 2:
            return j
    return 0
