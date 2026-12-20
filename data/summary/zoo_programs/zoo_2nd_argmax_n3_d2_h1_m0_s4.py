def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (near-hard selection, entropy 0.00 of max)
    # layer 0 passes on only pointed_up == 0: sufficiency 0.962 (position and value alone 0.551; with pointed too, 0.984)
    # at the other tokens alone 0.846 (floor 0.569); at the readout token alone 0.859 (floor 0.618)
    # units that carry it (R² from position and value → with pointed_up; all of layer 0's units 0.22→0.60): OV 1 0.04→0.51, OV 0 0.27→0.63
    pointed = [x[{0: 1, 1: 0, 2: 0}[i]] for i in range(n)]

    pointed_up = [pointed[i] > x[i] for i in range(n)]

    # layer 1 · readout attention: 0.60 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # when that token is the readout token itself, it answers from its own state (0.11 attention on itself)
    # the answer's logit margin, 10.5: +18.7 from layer 1's attention, -8.2 from the readout token's own residual
    return max(range(n), key=lambda j: {0: 5.3, 1: -5.1}[int(pointed_up[j] == 0)] * x[j] + {(0, 0): 4.9, (0, 1): -8.5, (1, 0): -7.9, (1, 1): 5.4}[(int(pointed_up[j] == 0), int(pointed_up[n - 1] == 0))])
