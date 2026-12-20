def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.88 of max)
    # layer 0 passes on only min(above, 2): sufficiency 0.880 (position and value alone 0.720; with up_plus3 too, 0.937)
    # at the other tokens alone 0.851 (floor 0.713); at the readout token alone 0.959 (floor 0.902)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.32→0.52): OV 0 0.41→0.62, OV 1 0.26→0.46, MLP 0 0.71→0.85, MLP 1 0.61→0.72
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.26 of its weight on the chosen token
    # the answer's logit margin, 5.3: -0.2 from layer 1's attention, +11.0 from its MLP, -5.5 from the readout token's own residual
    return max(range(n), key=lambda j: {0: -6.2, 1: -1, 2: 4.7, 3: 2.5}[j] + {0: -1.2, 1: 2.8, 2: -1.2}[min(above[j], 2)])
