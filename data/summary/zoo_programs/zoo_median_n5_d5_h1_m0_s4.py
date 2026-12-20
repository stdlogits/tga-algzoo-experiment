def median_n5(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.88 of max)
    # layer 0 passes on only min(above, 3): sufficiency 0.856 (position and value alone 0.093; with above_before too, 0.886)
    # at the other tokens alone 0.905 (floor 0.231); at the readout token alone 0.947 (floor 0.731)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.70→0.87): OV 0 0.53→0.81, OV 2 0.67→0.89, OV 3 0.55→0.76
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.90 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 2]
    return sum(picked) / len(picked) if picked else 0.0
