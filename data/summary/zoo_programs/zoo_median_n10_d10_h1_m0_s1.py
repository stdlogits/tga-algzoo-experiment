def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.94 of max)
    # layer 0 passes on only min(above, 7): sufficiency 0.682 (position and value alone 0.473; with avg too, 0.807)
    # at the other tokens alone 0.860 (floor 0.681); at the readout token alone 0.756 (floor 0.657)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.77→0.89): OV 7 0.60→0.84, OV 8 0.57→0.77, OV 0 0.65→0.83, OV 3 0.47→0.64, OV 1 0.76→0.90
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.36 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 4 or above[j] == 5]
    return sum(picked) / len(picked) if picked else 0.0
