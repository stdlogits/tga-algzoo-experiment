def second_argmax_n8(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.86 of max)
    # layer 0 passes on top_other: sufficiency 0.587 (position and value alone 0.377; with above too, 0.724)
    # at the other tokens alone 0.696 (floor 0.468); at the readout token alone 0.799 (floor 0.727)
    # units that carry it (R² from position and value → with top_other; all of layer 0's units 0.86→0.91): no single unit
    top_other = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k != i]
        top_other[i] = max(vals) if vals else 0.0

    # layer 1 · readout attention: 0.58 of its weight on the chosen token; its value votes for its own position (84% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.01 attention on itself)
    return max(range(n), key=lambda j: -3.2 * x[j] ** 2 + {0: 0, 1: -0.13, 2: 0.057, 3: 0.069, 4: 0.049, 5: 0, 6: -0.15, 7: 0.098}[j] + 7.9 * x[j] * top_other[j])
