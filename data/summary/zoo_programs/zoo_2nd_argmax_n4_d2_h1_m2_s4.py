def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.89 of max)
    # layer 0 passes on top_other: sufficiency 0.596 (position and value alone 0.466; with avg too, 0.651)
    # at the other tokens alone 0.790 (floor 0.627); at the readout token alone 0.669 (floor 0.560)
    # units that carry it (R² from position and value → with top_other; all of layer 0's units 0.47→0.77): OV 1 0.17→0.71, OV 0 0.62→0.83, MLP 1 0.57→0.76
    top_other = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k != i]
        top_other[i] = max(vals) if vals else 0.0

    # layer 1 · readout attention: 0.30 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 0% of attention's margin)
    # the answer's logit margin, 2.7: +0.1 from layer 1's attention, +8.6 from its MLP, -6.0 from the readout token's own residual
    return max(range(n), key=lambda j: 1.9 * x[j] + {0: 0, 1: 0.096, 2: -0.33, 3: 0.22}[j] + 4.2 * top_other[j])
