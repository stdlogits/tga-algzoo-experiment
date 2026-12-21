def median_n10(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p10_rank3 = [0] * n
    for i in range(n):
        p10_rank3[i] = max((k for k in range(n) if rank[k] == 3), key=lambda k: k, default=0)

    g10_x_rank3 = [x[p10_rank3[i]] for i in range(n)]

    p10_rank4 = [0] * n
    for i in range(n):
        p10_rank4[i] = max((k for k in range(n) if rank[k] == 4), key=lambda k: k, default=0)

    g10_x_rank4 = [x[p10_rank4[i]] for i in range(n)]

    p10_rank5 = [0] * n
    for i in range(n):
        p10_rank5[i] = max((k for k in range(n) if rank[k] == 5), key=lambda k: k, default=0)

    g10_x_rank5 = [x[p10_rank5[i]] for i in range(n)]

    p10_rank6 = [0] * n
    for i in range(n):
        p10_rank6[i] = max((k for k in range(n) if rank[k] == 6), key=lambda k: k, default=0)

    g10_x_rank6 = [x[p10_rank6[i]] for i in range(n)]

    out = [0.265625 * g10_x_rank5[i] + 0.234375 * g10_x_rank3[i] + 0.21875 * g10_x_rank6[i] + 0.25 * g10_x_rank4[i] for i in range(n)]

    j = n - 1
    return out[j]

# median_n10: agreement with the model 0.7562 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k], rank[k] (R2 0.9990) the top level holds 0.991 of the attention, one key in 0.05 of rows; values carry k, rank[k]; output = f(__pos, rank) R2 0.9993
#   layer 1 head 0: reads rank[i], __pos[k], rank[k] (R2 0.6314) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, g10_rank_pos3, g10_rank_pos8, g10_rank_pos6) R2 0.5389
#   readout: reads g10_x_rank5[i], g10_x_rank3[i], g10_x_rank6[i], g10_x_rank4[i] (R2 0.9406) 
