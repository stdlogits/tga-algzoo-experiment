def argmedian_n11(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank5 = [0] * n
    for i in range(n):
        p00_rank5[i] = max((k for k in range(n) if rank[k] == 5), key=lambda k: k, default=0)

    out = [p00_rank5[i] for i in range(n)]

    j = n - 1
    return out[j]

# argmedian_n11: agreement with the model 0.9492 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.7428) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.3066
#   layer 1 head 0: reads p00_rank0[i], p00_rank8[i], __pos[k], rank[k] (R2 0.7754) the top level holds 0.997 of the attention, one key in 0.00 of rows; values carry k, rank[k], p00_rank5[k], p00_rank6[k]; output = f(p00_rank5, c10_rank_lt_rank, p00_rank6, p00_rank4) R2 0.9308
#   readout: reads p00_rank5[i] (R2 0.7418) 
