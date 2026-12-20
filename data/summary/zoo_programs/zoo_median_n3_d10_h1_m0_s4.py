def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 1.00 of max)
    # layer 0 passes on above: sufficiency 0.441 (position and value alone 0.164; with avg too, 0.874)
    # at the other tokens alone 0.680 (floor 0.557); at the readout token alone 0.502 (floor 0.265)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.34→0.66): OV 7 0.33→0.66, OV 3 0.34→0.66, OV 1 0.30→0.59, OV 4 0.25→0.39, OV 5 0.46→0.59
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.98 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
