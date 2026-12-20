def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.42 of max)
    # layer 0 passes on top_at: sufficiency 0.625 (position and value alone 0.447; with above too, 0.811)
    # at the other tokens alone 0.884 (floor 0.699); at the readout token alone 0.646 (floor 0.576)
    # units that carry it (R² from position and value → with top_at; all of layer 0's units 0.51→0.69): OV 1 0.51→0.70, OV 0 0.51→0.70
    top_at = [0] * n
    for i in range(n):
        top_at[i] = max(range(n), key=lambda k: x[k])

    # layer 1 · readout attention: 0.36 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 6.3: +4.6 from layer 1's attention, +1.7 from the readout token's own residual
    return max(range(n), key=lambda j: (top_at[j] != j, x[j]))
