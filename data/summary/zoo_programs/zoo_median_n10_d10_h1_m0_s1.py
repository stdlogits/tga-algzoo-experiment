def median_n10(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank4 = [0] * n
    for i in range(n):
        p00_rank4[i] = max((k for k in range(n) if rank[k] == 4), key=lambda k: k, default=0)

    g00_x_rank4 = [x[p00_rank4[i]] for i in range(n)]

    p00_rank5 = [0] * n
    for i in range(n):
        p00_rank5[i] = max((k for k in range(n) if rank[k] == 5), key=lambda k: k, default=0)

    g00_x_rank5 = [x[p00_rank5[i]] for i in range(n)]

    out = [0.5 * g00_x_rank4[i] + 0.5 * g00_x_rank5[i] for i in range(n)]

    j = n - 1
    return out[j]

# median_n10: agreement with the model 0.9621 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.7535) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.4645
#   layer 1 head 0: reads rank[i], p00_rank0[i], rank[k], p00_rank1[k] (R2 0.7713) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, p00_rank0[k], p00_rank9[k]; output = f(rank, p00_rank4, p00_rank5, p00_rank2) R2 0.4611
#   readout: reads g00_x_rank4[i], g00_x_rank5[i] (R2 0.9986) 
