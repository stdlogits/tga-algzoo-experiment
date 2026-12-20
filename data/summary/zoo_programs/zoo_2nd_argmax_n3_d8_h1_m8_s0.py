def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.08 of max)
    # layer 0 passes on above: sufficiency 0.994 (position and value alone 0.624)
    # at the other tokens alone 0.937 (floor 0.856); at the readout token alone 0.951 (floor 0.649)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.42→0.67): MLP 0 0.42→0.81, OV 4 0.12→0.35, OV 0 0.48→0.70, OV 1 0.12→0.34, MLP 4 0.55→0.74
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.33 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 13% of attention's margin)
    # the answer's logit margin, 16.0: +4.0 from layer 1's attention, +6.3 from its MLP, +5.7 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
