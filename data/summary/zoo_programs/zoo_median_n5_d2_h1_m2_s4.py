def median_n5(x):
    n = len(x)

    a10_x = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n)]
        a10_x[i] = sum(vals) / len(vals) if vals else 0.0

    out = [0.984375 * a10_x[i] for i in range(n)]

    j = n - 1
    return out[j]

# median_n5: agreement with the model 0.5271 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k], rank[k] (R2 0.8719) the top level holds 0.992 of the attention, one key in 0.00 of rows; values carry k, rank[k]; output = f(c00_pos_lt_pos, c00_pos_lt_rank, __pos, rank) R2 0.6008
#   layer 0 MLP: reads i, rank[i], a00_rank[i] (R2 0.7500) 
#   layer 1 head 0: reads rank[i], m0[k], a00_rank[k], __pos[k] (R2 0.5958) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry m0[k], x[k]; output = f(a10_m0, rank, c10_m0_lt_m0) R2 0.1134
#   layer 1 MLP: reads a10_m0[i], rank[i], c10_m0_lt_m0[i] (R2 0.0390) 
#   readout: reads a10_x[i] (R2 0.7763) 
