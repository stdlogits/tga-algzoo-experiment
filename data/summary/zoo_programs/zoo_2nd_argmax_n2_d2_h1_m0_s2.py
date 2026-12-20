def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.33 of max)
    # layer 0 passes on only above == 0: sufficiency 1.000 (position and value alone 0.791)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.13→0.39): OV 1 0.06→0.35, OV 0 0.19→0.43
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.25 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 37% of attention's margin)
    # the answer's logit margin, 12.5: +9.2 from layer 1's attention, +3.4 from the readout token's own residual
    for j in range(n):
        if above[j] != 0:
            return j
    return 0
