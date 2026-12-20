def second_argmax_n2(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.75 of max)
    # layer 0 passes on next_up: sufficiency 1.000 (position and value alone 0.938)
    # units that carry it (R² from position and value → with next_up; all of layer 0's units 0.55→0.83): MLP 2 0.45→0.98, MLP 0 0.45→0.98, MLP 3 0.46→0.98, OV 2 0.12→0.53, OV 1 0.54→0.77
    next_up = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if x[k] > x[i]]
        next_up[i] = min(vals) if vals else 9.0

    # layer 1 · readout attention: 0.50 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 50% of attention's margin)
    # the answer's logit margin, 13.5: +12.0 from layer 1's attention, -0.0 from its MLP, +1.5 from the readout token's own residual
    return max(range(n), key=lambda j: -0.93 * next_up[j])
