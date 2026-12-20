def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.47 of max)
    # layer 0 passes on only above == 0: sufficiency 1.000 (position and value alone 0.917)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.10→0.46): MLP 1 0.47→0.88, OV 3 0.01→0.40, OV 2 0.21→0.55, OV 0 0.19→0.51, MLP 3 0.27→0.59
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.49 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # when that token is the readout token itself, it answers from its own state (0.40 attention on itself)
    # the answer's logit margin, 26.7: +1.3 from layer 1's attention, +6.3 from its MLP, +19.1 from the readout token's own residual
    for j in range(n):
        if above[j] != 0:
            return j
    return 0
