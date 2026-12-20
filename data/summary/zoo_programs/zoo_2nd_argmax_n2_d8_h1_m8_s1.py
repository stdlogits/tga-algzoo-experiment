def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.34 of max)
    # layer 0 passes on only above == 0: sufficiency 1.000 (position and value alone 0.915)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.08→0.44): OV 3 0.04→0.44, OV 5 0.04→0.40, OV 0 0.17→0.53, OV 6 0.11→0.46, MLP 5 0.22→0.49
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 1.00 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 20.0: +6.7 from layer 1's attention, +6.5 from its MLP, +6.8 from the readout token's own residual
    for j in range(n):
        if above[j] != 0:
            return j
    return 0
