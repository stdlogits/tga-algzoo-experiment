def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.30 of max)
    # layer 0 passes on bottom_at: sufficiency 0.762 (position and value alone 0.514; with above too, 0.998)
    # at the other tokens alone 0.836 (floor 0.638); at the readout token alone 0.810 (floor 0.638)
    # units that carry it (R² from position and value → with bottom_at; all of layer 0's units 0.52→0.73): MLP 0 0.38→0.75, OV 7 0.46→0.75, MLP 2 0.34→0.56, MLP 3 0.06→0.27, MLP 5 0.36→0.56
    bottom_at = [0] * n
    for i in range(n):
        bottom_at[i] = min(range(n), key=lambda k: x[k])

    # layer 1 · readout attention: 0.66 of its weight on the chosen token; its value votes for its own position (66% of attention's margin)
    # the answer's logit margin, 16.0: +13.1 from layer 1's attention, +2.9 from its MLP, -0.0 from the readout token's own residual
    return max(range(n), key=lambda j: (bottom_at[j] != j, -x[j]))
