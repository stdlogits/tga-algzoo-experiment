def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.85 of max)
    # layer 0 passes on only above == 1: sufficiency 0.999 (position and value alone 0.408)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.44→0.82): MLP 3 0.39→0.82, MLP 1 0.41→0.82, OV 1 0.54→0.80, MLP 6 0.60→0.84, OV 6 0.63→0.85
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.98 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 19.4: +14.8 from layer 1's attention, +0.1 from its MLP, +4.5 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
