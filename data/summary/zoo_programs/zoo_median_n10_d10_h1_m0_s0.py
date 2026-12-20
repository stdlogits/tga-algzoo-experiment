def median_n10(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.94 of max)
    # layer 0 passes on only min(above, 7): sufficiency 0.595 (position and value alone 0.516; with avg too, 0.778)
    # at the other tokens alone 0.858 (floor 0.698); at the readout token alone 0.648 (floor 0.516)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.73→0.88): OV 1 0.61→0.85, OV 4 0.70→0.89, OV 9 0.67→0.85, OV 0 0.72→0.90, OV 3 0.74→0.91
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.37 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 4 or above[j] == 5]
    return sum(picked) / len(picked) if picked else 0.0
