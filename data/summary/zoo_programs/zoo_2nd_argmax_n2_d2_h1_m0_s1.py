def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.37 of max)
    # layer 0 passes on next_down: sufficiency 1.000 (position and value alone 0.831)
    # units that carry it (R² from position and value → with next_down; all of layer 0's units 0.33→0.57): OV 0 0.34→0.57
    next_down = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if x[k] < x[i]]
        next_down[i] = max(vals) if vals else -9.0

    # layer 1 · readout attention: 0.41 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # when that token is the readout token itself, it answers from its own state (0.00 attention on itself)
    # the answer's logit margin, 66.1: +19.9 from layer 1's attention, +46.2 from the readout token's own residual
    return max(range(n), key=lambda j: -0.93 * next_down[j])
