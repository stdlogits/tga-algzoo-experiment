def median_n5(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    a00_x = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n) if k < 4 or (rank[i] < 3 and k > i)]
        a00_x[i] = sum(vals) / len(vals) if vals else 0.0

    p00_rank4 = [0] * n
    for i in range(n):
        p00_rank4[i] = max((k for k in range(n) if (k < 4 or (rank[i] < 3 and k > i)) and rank[k] == 4), key=lambda k: k, default=0)

    g00_x_rank4 = [x[p00_rank4[i]] for i in range(n)]

    out = [0.890625 * a00_x[i] + 0.179688 * x[i] - 0.078125 * g00_x_rank4[i] + 0.0703 for i in range(n)]

    j = n - 1
    return out[j]

# median_n5: agreement with the model 0.5032 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], __pos[k], rank[k] (R2 0.9125) the top level holds 0.997 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(a00_rank, rank, __pos) R2 0.1916
#   layer 0 MLP: reads i, c00_rank_lt_rank[i], a00_rank[i], p00_rank3[i] (R2 0.8072) 
#   layer 1 head 0: reads m0[i], p00_rank4[i], m0[k], __pos[k] (R2 0.7840) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry m0[k], p00_rank4[k]; output = f(m0, p00_rank4, a10_m0, p00_rank3) R2 0.1873
#   layer 1 MLP: reads a10_m0[i], p00_rank3[i], p00_rank4[i], rank[i] (R2 0.0612) 
#   readout: reads a00_x[i], x[i], g00_x_rank4[i] (R2 0.7532) 
