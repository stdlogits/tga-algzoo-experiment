def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.95 of max)
    # layer 0 passes on only min(above, 7): sufficiency 0.580 (position and value alone 0.500; with avg too, 0.768)
    # at the other tokens alone 0.858 (floor 0.694); at the readout token alone 0.636 (floor 0.511)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.75→0.88): OV 4 0.32→0.64, OV 6 0.55→0.82, OV 3 0.71→0.89, OV 7 0.72→0.89, OV 1 0.70→0.86
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.35 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 4 or above[j] == 5]
    return sum(picked) / len(picked) if picked else 0.0
