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

    out = [0.398438 * g10_x_rank4[i] + 0.355469 * g10_x_rank5[i] + 0.136719 * g10_x_rank6[i] + 0.109375 * g10_x_rank3[i] - 0.0039 for i in range(n)]

    j = n - 1
    return out[j]

# median_n10: agreement with the model 0.8215 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], rank[k], __pos[k] (R2 0.7441) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(__pos, rank) R2 0.2397
#   layer 1 head 0: reads rank[i], p00_rank1[i], rank[k], __pos[k] (R2 0.5319) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, p00_rank9[k], p00_rank0[k], x[k], a00_x[k], g00_x_rank2[k], g00_x_rank3[k], g00_x_rank4[k], g00_x_rank5[k], g00_x_rank6[k], g00_x_rank7[k]; output = f(rank, g10_rank_pos1, g10_rank_pos2, g10_rank_pos5) R2 0.5043
#   readout: reads g10_x_rank4[i], g10_x_rank5[i], g10_x_rank6[i], g10_x_rank3[i] (R2 0.9682) 
