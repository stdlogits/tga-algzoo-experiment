def second_argmax_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.64 of max)
    # layer 0 passes on above: sufficiency 0.809 (position and value alone 0.492; with above_after too, 0.855)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.93→0.96): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.33 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 6.5: +4.6 from layer 1's attention, +1.9 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
