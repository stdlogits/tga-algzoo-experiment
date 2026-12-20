def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.32 of max)
    # layer 0 passes on top_other: sufficiency 0.984 (position and value alone 0.746; with above_before too, 0.999)
    # units that carry it (R² from position and value → with top_other; all of layer 0's units 0.77→0.99): OV 0 0.11→0.98, MLP 1 0.50→0.98
    top_other = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k != i]
        top_other[i] = max(vals) if vals else 0.0

    # layer 1 · readout attention: 0.90 of its weight on the chosen token; its value votes for its own position (97% of attention's margin)
    # the answer's logit margin, 12.2: +7.7 from layer 1's attention, -0.3 from its MLP, +4.8 from the readout token's own residual
    return max(range(n), key=lambda j: 7.5 * (top_other[j] > x[n - 1]))
