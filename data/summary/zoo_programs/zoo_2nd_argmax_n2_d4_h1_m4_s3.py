def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.52 of max)
    # layer 0 passes on only above == 0: sufficiency 1.000 (position and value alone 0.910)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.26→0.50): MLP 1 0.40→0.71, OV 1 0.15→0.45, OV 3 0.16→0.41, OV 0 0.18→0.40, OV 2 0.14→0.36
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.50 of its weight on the chosen token; its value votes for its own position (98% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.00 attention on itself)
    # the answer's logit margin, 24.2: +9.4 from layer 1's attention, +10.6 from its MLP, +4.2 from the readout token's own residual
    for j in range(n):
        if above[j] != 0:
            return j
    return 0
