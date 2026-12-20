def median_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.86 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.951 (position and value alone 0.025)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.86→0.94): OV 5 0.51→0.74, OV 7 0.72→0.87, OV 9 0.82→0.94
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.94 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 2]
    return sum(picked) / len(picked) if picked else 0.0
