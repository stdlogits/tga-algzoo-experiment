def argmedian_n7(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.87 of max)
    # layer 0 passes on only above == 3: sufficiency 0.989 (position and value alone 0.307)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.56→0.83): MLP 2 0.37→0.80, MLP 6 0.40→0.81, MLP 7 0.39→0.79, MLP 5 0.47→0.85, MLP 1 0.39→0.74
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.83 of its weight on the chosen token; its value votes for its own position (97% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.21 attention on itself)
    # the answer's logit margin, 11.9: +7.3 from layer 1's attention, +3.6 from its MLP, +1.0 from the readout token's own residual
    for j in range(n):
        if above[j] == 3:
            return j
    return 0
