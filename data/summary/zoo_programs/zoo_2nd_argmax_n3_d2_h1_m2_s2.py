def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.26 of max)
    # layer 0 passes on bottom_at: sufficiency 0.614 (position and value alone 0.417; with partner_mean too, 0.888)
    # at the other tokens alone 0.693 (floor 0.503); at the readout token alone 0.672 (floor 0.584)
    # units that carry it (R² from position and value → with bottom_at; all of layer 0's units 0.47→0.67): OV 0 0.04→0.45, OV 1 0.04→0.45, MLP 1 0.56→0.74, MLP 0 0.41→0.56
    bottom_at = [0] * n
    for i in range(n):
        bottom_at[i] = min(range(n), key=lambda k: x[k])

    # layer 1 · readout attention: 0.36 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 17% of attention's margin)
    # the answer's logit margin, 8.6: +2.4 from layer 1's attention, +3.6 from its MLP, +2.5 from the readout token's own residual
    return max(range(n), key=lambda j: (bottom_at[j] != j, -x[j]))
