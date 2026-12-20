def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.04 of max)
    # layer 0 passes on bottom_at: sufficiency 0.648 (position and value alone 0.444; with above too, 0.836)
    # at the other tokens alone 1.000 (floor 0.642); at the readout token alone 0.649 (floor 0.646): the readout token's own state carries more than bottom_at
    # units that carry it (R² from position and value → with bottom_at; all of layer 0's units 0.40→0.61): OV 3 0.16→0.61, OV 1 0.18→0.63, OV 2 0.16→0.61, MLP 2 0.70→0.84, MLP 3 0.80→0.93
    bottom_at = [0] * n
    for i in range(n):
        bottom_at[i] = min(range(n), key=lambda k: x[k])

    # layer 1 · readout attention: 0.29 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 41% of attention's margin)
    # the answer's logit margin, 12.9: +10.2 from layer 1's attention, +1.3 from its MLP, +1.4 from the readout token's own residual
    return max(range(n), key=lambda j: (bottom_at[j] != j, -x[j]))
