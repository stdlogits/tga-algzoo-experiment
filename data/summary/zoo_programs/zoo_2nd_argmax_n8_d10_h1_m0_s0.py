def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (every token puts 0.46 of its weight on the largest value, 3.7× uniform, whatever its own rank, entropy 0.51 of max)
    # layer 0 passes on top_at: sufficiency 0.215 (position and value alone 0.188; with x_plus2 too, 0.296)
    # at the other tokens alone 0.980 (floor 0.086); at the readout token alone 0.218 (floor 0.227): the readout token's own state carries more than top_at
    # units that carry it (R² from position and value → with top_at; all of layer 0's units 0.12→0.81): OV 0 0.08→0.94, OV 5 0.05→0.83, OV 8 0.04→0.81, OV 1 0.11→0.84, OV 3 0.11→0.82
    top_at = [0] * n
    for i in range(n):
        top_at[i] = max(range(n), key=lambda k: x[k])

    # layer 1 · readout attention: 0.14 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 14% of attention's margin)
    # the answer's logit margin, 25.5: +21.7 from layer 1's attention, +3.8 from the readout token's own residual
    return max(range(n), key=lambda j: (top_at[j] != j, x[j]))
