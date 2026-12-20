def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.66 of max)
    # layer 0 passes on above: sufficiency 0.990 (position and value alone 0.547)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.60→0.80): MLP 5 0.25→0.68, MLP 7 0.23→0.54, MLP 1 0.38→0.68, MLP 2 0.40→0.65, MLP 0 0.49→0.64
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.34 of its weight on the chosen token; the other tokens decide it: each votes against its own position (the chosen token's own vote is 43% of attention's margin)
    # when that token is the readout token itself, it answers from its own state (0.00 attention on itself)
    # the answer's logit margin, 22.1: +15.0 from layer 1's attention, -3.1 from its MLP, +10.2 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
