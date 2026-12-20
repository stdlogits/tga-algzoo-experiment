def median_n3(x):
    n = len(x)

    # layer 0 · attention (a soft kernel over values, entropy 0.99 of max)
    # layer 0 passes on above: sufficiency 0.417 (position and value alone 0.170; with avg too, 0.829)
    # at the other tokens alone 0.686 (floor 0.547); at the readout token alone 0.564 (floor 0.290)
    # units that carry it (R² from position and value → with above; all of layer 0's units 0.34→0.66): OV 0 0.34→0.67, OV 6 0.34→0.67, OV 4 0.33→0.64, OV 5 0.27→0.52, OV 9 0.32→0.55
    above = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] > x[i]:
                above[i] += 1

    # layer 1 · readout attention: 0.98 of its weight on these tokens
    picked = [x[j] for j in range(n) if above[j] == 1]
    return sum(picked) / len(picked) if picked else 0.0
