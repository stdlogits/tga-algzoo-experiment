def median_n10(x):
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

    p00_rank4 = [0] * n
    for i in range(n):
        p00_rank4[i] = max((k for k in range(n) if rank[k] == 4), key=lambda k: k, default=0)

    g00_x_rank4 = [x[p00_rank4[i]] for i in range(n)]

    p00_rank5 = [0] * n
    for i in range(n):
        p00_rank5[i] = max((k for k in range(n) if rank[k] == 5), key=lambda k: k, default=0)

    g00_x_rank5 = [x[p00_rank5[i]] for i in range(n)]

    p00_rank6 = [0] * n
    for i in range(n):
        p00_rank6[i] = max((k for k in range(n) if rank[k] == 6), key=lambda k: k, default=0)

    g00_x_rank6 = [x[p00_rank6[i]] for i in range(n)]

    out = [0.367188 * a00_x[i] + 0.1875 * g00_x_rank5[i] + 0.296875 * g00_x_rank4[i] + 0.140625 * g00_x_rank6[i] - 0.0391 for i in range(n)]

    j = n - 1
    return out[j]

# median_n10: agreement with the model 0.7296 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k], rank[k] (R2 0.9483) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(__pos, rank) R2 0.9541
#   layer 1 head 0: reads p00_rank2[i], __pos[k], rank[k], p00_rank8[k] (R2 0.9185) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], p00_rank9[k], p00_rank0[k]; output = f(rank, p00_rank0, p00_rank1, p00_rank8) R2 0.4300
#   readout: reads a00_x[i], g00_x_rank5[i], g00_x_rank4[i], g00_x_rank6[i] (R2 0.9270) 
