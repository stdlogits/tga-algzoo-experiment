def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.91 of max)
    # layer 0 passes on only above == 5: sufficiency 0.912 (position and value alone 0.158)
    # at the other tokens alone 0.915 (floor 0.200); at the readout token alone 0.975 (floor 0.922)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.64→0.94): MLP 6 0.54→0.92, MLP 7 0.64→0.94, MLP 1 0.65→0.95, MLP 3 0.65→0.94, MLP 2 0.68→0.95
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.82 of its weight on the chosen token; its value votes for its own position (100% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.18 attention on itself)
    # the answer's logit margin, 8.6: +7.1 from layer 1's attention, +1.2 from its MLP, +0.3 from the readout token's own residual
    for j in range(n):
        if above[j] == 5:
            return j
    return 0
