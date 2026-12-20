def argmedian_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.85 of max)
    # layer 0 passes on only above == 2: sufficiency 0.996 (position and value alone 0.281)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.63→0.88): MLP 0 0.10→0.73, MLP 3 0.34→0.85, MLP 7 0.43→0.81, MLP 2 0.44→0.81, MLP 6 0.50→0.84
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.78 of its weight on the chosen token; its value votes for its own position (84% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.03 attention on itself)
    # the answer's logit margin, 15.9: +11.5 from layer 1's attention, +1.4 from its MLP, +3.1 from the readout token's own residual
    for j in range(n):
        if above[j] == 2:
            return j
    return 0
