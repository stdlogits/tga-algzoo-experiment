def median_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.85 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.954 (position and value alone 0.021)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.82→0.93): OV 3 0.68→0.88, OV 8 0.74→0.90, OV 2 0.73→0.88, OV 4 0.81→0.93, OV 1 0.83→0.95
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.95 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 2]
    return sum(picked) / len(picked) if picked else 0.0
