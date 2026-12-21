def median_n5(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    a00_x = [0.0] * n
    for i in range(n):
        vals = [x[k] for k in range(n)]
        a00_x[i] = sum(vals) / len(vals) if vals else 0.0

    p00_rank1 = [0] * n
    for i in range(n):
        p00_rank1[i] = max((k for k in range(n) if rank[k] == 1), key=lambda k: k, default=0)

    g00_x_rank1 = [x[p00_rank1[i]] for i in range(n)]

    p00_rank2 = [0] * n
    for i in range(n):
        p00_rank2[i] = max((k for k in range(n) if rank[k] == 2), key=lambda k: k, default=0)

    g00_x_rank2 = [x[p00_rank2[i]] for i in range(n)]

    p00_rank3 = [0] * n
    for i in range(n):
        p00_rank3[i] = max((k for k in range(n) if rank[k] == 3), key=lambda k: k, default=0)

    g00_x_rank3 = [x[p00_rank3[i]] for i in range(n)]

    out = [0.738281 * g00_x_rank2[i] + 0.054688 * a00_x[i] + 0.101562 * g00_x_rank1[i] + 0.089844 * g00_x_rank3[i] for i in range(n)]

    j = n - 1
    return out[j]

# median_n5: agreement with the model 0.7507 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.4971) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(__pos, rank) R2 0.2271
#   layer 0 MLP: reads rank[i], i, p00_rank2[i], p00_rank1[i] (R2 0.4821) 
#   layer 1 head 0: reads m0[i], p00_rank0[i], p00_rank4[i], m0[k] (R2 0.8540) the top level holds 0.997 of the attention, one key in 0.00 of rows; values carry m0[k], p00_rank1[k], p00_rank0[k], p00_rank4[k], x[k]; output = f(rank, a10_m0, m0, p00_rank3) R2 0.4475
#   layer 1 MLP: reads rank[i], a10_m0[i], p00_rank0[i], p00_rank2[i] (R2 0.3006) 
#   readout: reads g00_x_rank2[i], a00_x[i], g00_x_rank1[i], g00_x_rank3[i] (R2 0.9379) 
