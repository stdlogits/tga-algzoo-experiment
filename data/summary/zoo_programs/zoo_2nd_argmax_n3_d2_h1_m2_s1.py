def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.83 of max)
    # layer 0 passes on bottom_at: sufficiency 0.706 (position and value alone 0.528; with above too, 0.795)
    # at the other tokens alone 0.934 (floor 0.773); at the readout token alone 0.669 (floor 0.537)
    # units that carry it (R² from position and value → with bottom_at; all of layer 0's units 0.93→0.96): OV 0 0.08→0.46
    bottom_at = [0] * n
    for i in range(n):
        bottom_at[i] = min(range(n), key=lambda k: x[k])

    # layer 1 · readout attention: 0.35 of its weight on the chosen token; its value votes for its own position (87% of attention's margin)
    # the answer's logit margin, 4.1: +1.4 from layer 1's attention, +2.8 from its MLP, -0.1 from the readout token's own residual
    return max(range(n), key=lambda j: (bottom_at[j] != j, -x[j]))
