def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.71 of max)
    # layer 0 passes on bottom_at: sufficiency 0.656 (position and value alone 0.343; with top_other_cmp too, 0.820)
    # at the other tokens alone 0.979 (floor 0.951); at the readout token alone 0.664 (floor 0.343): the readout token's own state carries more than bottom_at
    # units that carry it (R² from position and value → with bottom_at; all of layer 0's units 0.91→0.95): OV 1 0.54→0.78
    bottom_at = [0] * n
    for i in range(n):
        bottom_at[i] = min(range(n), key=lambda k: x[k])

    # layer 1 · readout attention: 0.36 of its weight on the chosen token; its value votes for its own position (64% of attention's margin)
    # the answer's logit margin, 5.8: +4.0 from layer 1's attention, +1.9 from the readout token's own residual
    return max(range(n), key=lambda j: (bottom_at[j] != j, -x[j]))
