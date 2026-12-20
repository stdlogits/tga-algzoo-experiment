def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.05 of max)
    # layer 0 passes on top_other: sufficiency 0.985 (position and value alone 0.760; with top_cmp too, 0.999)
    # units that carry it (R² from position and value → with top_other; all of layer 0's units 0.15→0.99): OV 1 0.02→0.99, OV 0 0.36→1.00
    top_other = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k != i]
        top_other[i] = max(vals) if vals else 0.0

    # layer 1 · readout attention: 0.52 of its weight on the chosen token; its value votes for its own position (70% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.08 attention on itself)
    # the answer's logit margin, 15.5: +9.9 from layer 1's attention, +5.6 from the readout token's own residual
    return max(range(n), key=lambda j: 6.9 * (top_other[j] > x[n - 1]))
