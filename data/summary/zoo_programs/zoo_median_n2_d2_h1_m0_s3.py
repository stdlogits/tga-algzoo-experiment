def median_n2(x):
    n = len(x)

    p00 = [0] * n
    for i in range(n):
        p00[i] = max((k for k in range(n) if k != i), key=lambda k: k, default=0)

    g00_x = [x[p00[i]] for i in range(n)]

    out = [0.5 * x[i] + 0.5 * g00_x[i] for i in range(n)]

    j = n - 1
    return out[j]

# median_n2: agreement with the model 0.9947 (behavioral)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k] (R2 0.3832) the top level holds 1.000 of the attention, one key in 1.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.3405
#   layer 1 head 0: reads rank[i], __pos[k] (R2 0.2915) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k; output = f(rank) R2 0.0003
#   readout: reads x[i], g00_x[i] (R2 1.0000) 
