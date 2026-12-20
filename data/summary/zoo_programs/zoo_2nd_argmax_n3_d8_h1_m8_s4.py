def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.03 of max)
    # layer 0 passes on bottom_at: sufficiency 0.653 (position and value alone 0.412; with above too, 0.836)
    # at the other tokens alone 1.000 (floor 0.692); at the readout token alone 0.649 (floor 0.630): the readout token's own state carries more than bottom_at
    # units that carry it (R² from position and value → with bottom_at; all of layer 0's units 0.35→0.75): OV 7 0.16→0.69, OV 2 0.20→0.69, OV 0 0.27→0.74, OV 1 0.29→0.72, OV 5 0.31→0.73
    bottom_at = [0] * n
    for i in range(n):
        bottom_at[i] = min(range(n), key=lambda k: x[k])

    # layer 1 · readout attention: 0.49 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 58% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.07 attention on itself)
    # the answer's logit margin, 14.1: +11.2 from layer 1's attention, +0.5 from its MLP, +2.4 from the readout token's own residual
    return max(range(n), key=lambda j: (bottom_at[j] != j, -x[j]))
