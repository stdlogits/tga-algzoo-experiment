def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.84 of max)
    # layer 0 passes on next_down: sufficiency 0.998 (position and value alone 0.829)
    # units that carry it (R² from position and value → with next_down; all of layer 0's units 0.56→0.87): OV 0 0.53→0.89, MLP 0 0.60→0.85, MLP 1 0.60→0.85, OV 1 0.72→0.94
    next_down = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if x[k] < x[i]]
        next_down[i] = max(vals) if vals else -9.0

    # layer 1 · readout attention: 0.50 of its weight on the chosen token; its value votes for its own position (74% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.00 attention on itself)
    # the answer's logit margin, 20.5: +16.8 from layer 1's attention, +0.0 from its MLP, +3.7 from the readout token's own residual
    return max(range(n), key=lambda j: -0.88 * next_down[j])
