def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.78 of max)
    # layer 0 passes on only above == 1: sufficiency 0.999 (position and value alone 0.499)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.58→0.89): MLP 3 0.34→0.85, MLP 2 0.34→0.84, MLP 1 0.32→0.78, MLP 0 0.24→0.60, OV 1 0.86→0.97
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.66 of its weight on the chosen token; its value votes for its own position (90% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.00 attention on itself)
    # the answer's logit margin, 15.0: +8.9 from layer 1's attention, +3.9 from its MLP, +2.1 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
