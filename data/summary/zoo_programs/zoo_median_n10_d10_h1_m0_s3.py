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

# median_n10: agreement with the model 0.9589 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.7578) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(rank, __pos) R2 0.4529
#   layer 1 head 0: reads rank[i], p00_rank0[i], rank[k], p00_rank7[k] (R2 0.7942) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, p00_rank0[k], p00_rank9[k], g00_x_rank5[k]; output = f(rank, p00_rank3, p00_rank8, p00_rank5) R2 0.4659
#   readout: reads g00_x_rank4[i], g00_x_rank5[i] (R2 0.9983) 
