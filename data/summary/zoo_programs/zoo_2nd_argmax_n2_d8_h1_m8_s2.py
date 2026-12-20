def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.40 of max)
    # layer 0 passes on only above == 0: sufficiency 1.000 (position and value alone 0.924)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.18→0.45): MLP 0 0.29→0.63, MLP 2 0.28→0.60, MLP 5 0.33→0.64, MLP 3 0.34→0.63, OV 2 0.04→0.34
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.68 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.36 attention on itself)
    # the answer's logit margin, 37.2: +0.1 from layer 1's attention, +29.5 from its MLP, +7.7 from the readout token's own residual
    for j in range(n):
        if above[j] != 0:
            return j
    return 0
