def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.91 of max)
    # layer 0 passes on only above == 5: sufficiency 0.916 (position and value alone 0.119)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.60→0.89): MLP 1 0.48→0.89, MLP 4 0.43→0.76, MLP 5 0.54→0.85, MLP 2 0.61→0.92, MLP 7 0.71→0.95
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.93 of its weight on the chosen token; its value votes for its own position (100% of attention's margin)
    # the answer's logit margin, 9.2: +5.7 from layer 1's attention, +3.3 from its MLP, +0.1 from the readout token's own residual
    for j in range(n):
        if above[j] == 5:
            return j
    return 0
