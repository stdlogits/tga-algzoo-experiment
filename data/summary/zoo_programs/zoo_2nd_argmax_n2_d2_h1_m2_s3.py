def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.11 of max)
    # layer 0 passes on next_down: sufficiency 0.999 (position and value alone 0.774)
    # units that carry it (R² from position and value → with next_down; all of layer 0's units 0.25→0.76): OV 0 0.25→0.76
    next_down = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if x[k] < x[i]]
        next_down[i] = max(vals) if vals else -9.0

    # layer 1 · readout attention: 0.60 of its weight on the chosen token; its value votes for its own position (82% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.49 attention on itself)
    # the answer's logit margin, 13.3: +7.7 from layer 1's attention, +0.6 from its MLP, +5.0 from the readout token's own residual
    return max(range(n), key=lambda j: -0.89 * next_down[j])
