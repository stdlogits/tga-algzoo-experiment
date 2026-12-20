def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.10 of max)
    # layer 0 passes on only above == 0: sufficiency 1.000 (position and value alone 0.947)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.17→0.60): MLP 1 0.29→0.85, MLP 0 0.22→0.77, MLP 6 0.31→0.85, OV 1 0.07→0.61, OV 2 0.09→0.60
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.49 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 45% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.00 attention on itself)
    # the answer's logit margin, 35.9: +19.2 from layer 1's attention, -1.8 from its MLP, +18.5 from the readout token's own residual
    for j in range(n):
        if above[j] != 0:
            return j
    return 0
