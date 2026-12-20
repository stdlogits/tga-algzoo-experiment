def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.82 of max)
    # layer 0 passes on only above == 1: sufficiency 0.999 (position and value alone 0.396)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.56→0.84): MLP 0 0.27→0.75, MLP 4 0.28→0.75, MLP 6 0.34→0.79, MLP 5 0.38→0.81, MLP 1 0.60→0.89
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.95 of its weight on the chosen token; its value votes for its own position (99% of attention's margin)
    # the answer's logit margin, 17.4: +12.2 from layer 1's attention, +1.3 from its MLP, +4.0 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
