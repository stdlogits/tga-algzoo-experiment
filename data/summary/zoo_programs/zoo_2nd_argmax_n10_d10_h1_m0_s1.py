def second_argmax_n10(x):
    n = len(x)

    # layer 0 · attention (every token puts 0.27 of its weight on the largest value, 2.7× uniform, whatever its own rank, entropy 0.73 of max)
    # layer 0 passes on top_at: sufficiency 0.433 (position and value alone 0.283; with above too, 0.480)
    # at the other tokens alone 0.854 (floor 0.194); at the readout token alone 0.467 (floor 0.488)
    # units that carry it (R² from position and value → with top_at; all of layer 0's units 0.21→0.95): OV 3 0.04→0.95, OV 9 0.07→0.97, OV 7 0.12→0.97, OV 2 0.17→0.95, OV 5 0.19→0.96
    top_at = [0] * n
    for i in range(n):
        top_at[i] = max(range(n), key=lambda k: x[k])

    # layer 1 · readout attention: 0.06 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    # the answer's logit margin, 16.9: +10.1 from layer 1's attention, +6.8 from the readout token's own residual
    return max(range(n), key=lambda j: (top_at[j] != j, x[j]))
