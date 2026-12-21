def median_n2(x):
    n = len(x)

    p10 = [0] * n
    for i in range(n):
        p10[i] = max((k for k in range(n) if k < 1), key=lambda k: k, default=0)

    g10_x = [x[p10[i]] for i in range(n)]

    out = [0.5 * x[i] + 0.5 * g10_x[i] for i in range(n)]

    j = n - 1
    return out[j]

# median_n2: agreement with the model 0.9981 (behavioral)
#   layer 0 head 0: reads __pos[i], __pos[k], rank[k] (R2 0.8828) the top level holds 0.993 of the attention, one key in 1.00 of rows; values carry k, rank[k], x[k]; output = f(g00_rank, __pos) R2 0.3191
#   layer 1 head 0: reads rank[i], __pos[k] (R2 0.7127) the top level holds 0.992 of the attention, one key in 1.00 of rows; values carry k, rank[k], x[k], g00_x[k]; output = f(rank) R2 0.1425
#   readout: reads x[i], g10_x[i] (R2 1.0000) 
