def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.94 of max)
    # layer 0 passes on top_other: sufficiency 0.985 (position and value alone 0.751; with top_cmp too, 0.999)
    # units that carry it (R² from position and value → with top_other; all of layer 0's units 0.31→0.98): OV 1 0.27→0.99, OV 0 0.32→0.98
    top_other = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k != i]
        top_other[i] = max(vals) if vals else 0.0

    # layer 1 · readout attention: 0.69 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 13.1: +4.8 from layer 1's attention, +8.4 from the readout token's own residual
    return max(range(n), key=lambda j: 6.8 * (top_other[j] > x[n - 1]))
