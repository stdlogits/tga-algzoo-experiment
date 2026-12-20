def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.94 of max)
    # layer 0 passes on only min(above, 6): sufficiency 0.625 (position and value alone 0.468; with avg too, 0.775)
    # at the other tokens alone 0.853 (floor 0.696); at the readout token alone 0.731 (floor 0.643)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.72→0.82): OV 1 0.39→0.71, OV 0 0.69→0.87, OV 7 0.69→0.84, OV 5 0.74→0.88, OV 8 0.13→0.26
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.34 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 4 or above[j] == 5]
    return sum(picked) / len(picked) if picked else 0.0
