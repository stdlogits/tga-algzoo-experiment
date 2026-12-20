def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.67 of max)
    # layer 0 passes on above: sufficiency 0.963 (position and value alone 0.582)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.68→0.87): OV 1 0.05→0.40, MLP 0 0.62→0.85, MLP 1 0.71→0.89
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.35 of its weight on the chosen token; the other tokens decide it: they vote against other positions (the chosen token's own vote is 34% of attention's margin)
    # the answer's logit margin, 6.1: +2.6 from layer 1's attention, +2.5 from its MLP, +1.0 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
