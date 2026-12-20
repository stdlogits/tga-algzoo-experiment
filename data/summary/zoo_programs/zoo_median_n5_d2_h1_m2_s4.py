def median_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.64 of max)
    # layer 0 passes on above: sufficiency 0.394 (position and value alone 0.298; with avg too, 0.461)
    # at the other tokens alone 0.843 (floor 0.833); at the readout token alone 0.402 (floor 0.314)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.96→0.97): no single unit
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.66 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] in (1, 2, 3)]
    return sum(picked) / len(picked) if picked else 0.0
