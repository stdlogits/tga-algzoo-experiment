def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.00 of max)
    # layer 0 passes on only above == 0: sufficiency 1.000 (position and value alone 0.905)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.33→0.70): OV 1 0.00→0.50, OV 0 0.00→0.50, MLP 1 0.55→0.89, MLP 0 0.46→0.75
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.25 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 53% of attention's margin)
    # the answer's logit margin, 16.1: +4.7 from layer 1's attention, +0.0 from its MLP, +11.4 from the readout token's own residual
    for j in range(n):
        if above[j] != 0:
            return j
    return 0
