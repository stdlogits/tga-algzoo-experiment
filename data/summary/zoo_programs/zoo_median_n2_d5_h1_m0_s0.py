def median_n2(x):
    n = len(x)

    a00_x = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n)]
        a00_x[i] = sum(vals) / len(vals) if vals else 0.0

    out = [a00_x[i] for i in range(n)]

    j = n - 1
    return out[j]

# median_n2: agreement with the model 0.9974 (behavioral)
#   layer 0 head 0: reads rank[i], __pos[i], __pos[k] (R2 0.1472) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(rank, __pos) R2 0.1258
#   layer 1 head 0: reads rank[i], __pos[k] (R2 0.9759) the top level holds 1.000 of the attention, one key in 1.00 of rows; values carry k, rank[k], x[k]; output = f(rank) R2 0.3117
#   readout: reads a00_x[i] (R2 1.0000) 
