def second_argmax_n5(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.03 of max)
    # layer 0 passes on only partner_max_up == 0: sufficiency 0.984 (position and value alone 0.614)
    # units that carry it (R² from position and value → with partner_max_up; all of layer 0's units 0.49→0.71): OV 1 0.02→0.46, OV 0 0.71→0.83
    partner_max = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if (i in (0, 1, 2, 3) and k in (4,)) or (i in (4,) and k in (0, 1, 2, 3))]
        partner_max[i] = max(vals) if vals else 0.0

    partner_max_up = [partner_max[i] > x[i] for i in range(n)]

    # layer 1 · readout attention: 0.20 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 34% of attention's margin)
    return max(range(n), key=lambda j: {0: 2.4, 1: -4.7, 2: 3.7, 3: -4.7, 4: 3.3}[j] + {0: -0.52, 1: -0.1, 2: 0.35, 3: -0.12, 4: 2.3}[j] * x[j] + {(0, 0): -0.33, (0, 1): 1.9, (1, 0): 0.33, (1, 1): -6.5}[(int(partner_max_up[j] == 0), int(partner_max_up[n - 1] == 0))])
