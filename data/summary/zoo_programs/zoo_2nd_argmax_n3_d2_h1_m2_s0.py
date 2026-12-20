def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.04 of max)
    # layer 0 passes on bottom_at: sufficiency 0.759 (position and value alone 0.557; with pointed too, 0.962)
    # units that carry it (R² from position and value → with bottom_at; all of layer 0's units 0.71→0.85): OV 1 0.07→0.49, OV 0 0.08→0.49, MLP 0 0.69→0.85
    bottom_at = [0] * n
    for i in range(n):
        bottom_at[i] = min(range(n), key=lambda k: x[k])

    # layer 1 · readout attention: 0.30 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    # the answer's logit margin, 4.7: +2.7 from layer 1's attention, +1.1 from its MLP, +1.0 from the readout token's own residual
    return max(range(n), key=lambda j: (bottom_at[j] != j, -x[j]))
