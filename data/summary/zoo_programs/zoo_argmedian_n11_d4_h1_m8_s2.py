def argmedian_n11(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.92 of max)
    # layer 0 passes on only above == 5: sufficiency 0.895 (position and value alone 0.153)
    # at the other tokens alone 0.898 (floor 0.215); at the readout token alone 0.971 (floor 0.903)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.71→0.92): MLP 2 0.48→0.78, OV 0 0.60→0.86, MLP 6 0.65→0.88, MLP 4 0.72→0.93, OV 2 0.73→0.89
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.86 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 8.2: +8.4 from layer 1's attention, +0.6 from its MLP, -0.8 from the readout token's own residual
    for j in range(n):
        if above[j] == 5:
            return j
    return 0
