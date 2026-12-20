def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.97 of max)
    # layer 0 passes on bottom_at: sufficiency 0.717 (position and value alone 0.528; with above too, 0.872)
    # at the other tokens alone 0.796 (floor 0.628); at the readout token alone 0.757 (floor 0.612)
    # units that carry it (R² from position and value → with bottom_at; all of layer 0's units 0.98→0.99): OV 0 0.52→0.74, OV 1 0.57→0.75
    bottom_at = [0] * n
    for i in range(n):
        bottom_at[i] = min(range(n), key=lambda k: x[k])

    # layer 1 · readout attention: 0.34 of its weight on the chosen token
    # the answer's logit margin, 4.9: -3.0 from layer 1's attention, +13.6 from its MLP, -5.7 from the readout token's own residual
    return max(range(n), key=lambda j: (bottom_at[j] != j, -x[j]))
