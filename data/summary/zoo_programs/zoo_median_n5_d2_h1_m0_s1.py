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

    out = [0.710938 * g00_x_rank2[i] + 0.085938 * a00_x[i] + 0.109375 * g00_x_rank1[i] + 0.09375 * g00_x_rank3[i] + 0.0078 for i in range(n)]

    j = n - 1
    return out[j]

# median_n5: agreement with the model 0.7594 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.5850) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(__pos, rank) R2 0.2471
#   layer 1 head 0: reads p00_rank1[i], p00_rank0[i], __pos[k], rank[k] (R2 0.7179) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], p00_rank2[k], p00_rank3[k]; output = f(p00_rank0, p00_rank2, p00_rank1, p00_rank3) R2 0.0543
#   readout: reads g00_x_rank2[i], a00_x[i], g00_x_rank1[i], g00_x_rank3[i] (R2 0.9421) 
