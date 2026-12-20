def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.94 of max)
    # layer 0 passes on only min(above, 6): sufficiency 0.802 (position and value alone 0.632; with avg too, 0.846)
    # at the other tokens alone 0.840 (floor 0.666); at the readout token alone 0.896 (floor 0.855)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.76→0.88): OV 0 0.64→0.86, OV 6 0.59→0.80, OV 4 0.73→0.91, OV 1 0.71→0.88, OV 8 0.76→0.91
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.29 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 4 or above[j] == 5]
    return sum(picked) / len(picked) if picked else 0.0
