def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.02 of max)
    # layer 0 passes on bottom_at: sufficiency 0.639 (position and value alone 0.391; with x_plus1 too, 0.816)
    # at the other tokens alone 1.000 (floor 0.679); at the readout token alone 0.628 (floor 0.629): the readout token's own state carries more than bottom_at
    # units that carry it (R² from position and value → with bottom_at; all of layer 0's units 0.38→0.72): OV 2 0.16→0.70, OV 3 0.19→0.65, OV 1 0.34→0.67, MLP 0 0.70→0.88, OV 0 0.59→0.74
    bottom_at = [0] * n
    for i in range(n):
        bottom_at[i] = min(range(n), key=lambda k: x[k])

    # layer 1 · readout attention: 0.48 of its weight on the chosen token; its value votes for its own position (82% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.30 attention on itself)
    # the answer's logit margin, 14.1: +10.3 from layer 1's attention, +1.7 from its MLP, +2.2 from the readout token's own residual
    return max(range(n), key=lambda j: (bottom_at[j] != j, -x[j]))
