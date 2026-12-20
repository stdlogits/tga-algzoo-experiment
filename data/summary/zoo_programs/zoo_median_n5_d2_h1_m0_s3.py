def median_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.91 of max)
    # layer 0 passes on above: sufficiency 0.651 (position and value alone 0.644; with avg too, 0.767)
    # at the other tokens alone 0.717 (floor 0.723); at the readout token alone 0.833 (floor 0.800)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.76→0.85): OV 1 0.75→0.86
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.61 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] in (1, 2, 3)]
    return sum(picked) / len(picked) if picked else 0.0
