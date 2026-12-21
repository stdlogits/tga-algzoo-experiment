def second_argmax_n10(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank8 = [0] * n
    for i in range(n):
        p00_rank8[i] = max((k for k in range(n) if rank[k] == 8), key=lambda k: k, default=0)

    out = [p00_rank8[i] for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n10: agreement with the model 0.9970 (behavioral)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.7323) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.2183
#   layer 1 head 0: reads rank[i], p00_rank7[i], rank[k], p00_rank8[k] (R2 0.7577) the top level holds 0.967 of the attention, one key in 1.00 of rows; values carry k, rank[k], p00_rank9[k], p00_rank0[k]; output = f(p00_rank8, rank, p00_rank0, p00_rank3) R2 0.9551
#   readout: reads p00_rank8[i] (R2 0.9313) 
