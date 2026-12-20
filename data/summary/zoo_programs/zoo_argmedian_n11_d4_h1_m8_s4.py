def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.90 of max)
    # layer 0 passes on only above == 5: sufficiency 0.902 (position and value alone 0.172)
    # at the other tokens alone 0.904 (floor 0.249); at the readout token alone 0.974 (floor 0.901)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.69→0.94): MLP 2 0.64→0.94, MLP 6 0.68→0.95, OV 0 0.65→0.89, OV 2 0.72→0.92, MLP 1 0.79→0.96
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.87 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 8.2: +8.1 from layer 1's attention, +0.6 from its MLP, -0.5 from the readout token's own residual
    for j in range(n):
        if above[j] == 5:
            return j
    return 0
