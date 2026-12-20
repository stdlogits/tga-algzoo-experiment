def second_argmax_n4(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.83 of max)
    # layer 0 passes on only above == 1: sufficiency 0.999 (position and value alone 0.313)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.47→0.79): MLP 7 0.23→0.81, MLP 6 0.40→0.80, MLP 5 0.40→0.80, MLP 2 0.46→0.85, MLP 1 0.45→0.78
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.98 of its weight on the chosen token; its value votes for its own position (the other tokens' votes net slightly against it)
    # the answer's logit margin, 17.3: +16.1 from layer 1's attention, -0.8 from its MLP, +1.9 from the readout token's own residual
    for j in range(n):
        if above[j] == 1:
            return j
    return 0
