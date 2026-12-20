def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.51 of max)
    # layer 0 passes on top_other: sufficiency 0.680 (position and value alone 0.533; with above too, 0.727)
    # at the other tokens alone 0.786 (floor 0.676); at the readout token alone 0.814 (floor 0.722)
    # units that carry it (R² from position and value → with top_other; all of layer 0's units 0.55→0.59): OV 1 0.29→0.44
    top_other = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k != i]
        top_other[i] = max(vals) if vals else 0.0

    # layer 1 · readout attention: 0.22 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 6% of attention's margin)
    # the answer's logit margin, 1.1: +2.5 from layer 1's attention, -1.3 from the readout token's own residual
    return max(range(n), key=lambda j: 0.16 * x[j] ** 2 + {0: 1.7, 1: 1.4, 2: -5.8, 3: 1.2, 4: 1.5}[j] + {0: 1.3, 1: 2.6, 2: 1.1, 3: 1.9, 4: 2.6}[j] * x[j] + 4.1 * top_other[j] + -0.55 * x[j] * top_other[j])
