def second_argmax_n6(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank4 = [0] * n
    for i in range(n):
        p00_rank4[i] = max((k for k in range(n) if rank[k] == 4), key=lambda k: k, default=0)

    out = [p00_rank4[i] for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n6: agreement with the model 0.9944 (behavioral)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.7067) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.3728
#   layer 1 head 0: reads p00_rank0[i], p00_rank3[i], rank[k], p00_rank5[k] (R2 0.7669) the top level holds 0.968 of the attention, one key in 1.00 of rows; values carry rank[k], k, p00_rank5[k], p00_rank4[k]; output = f(p00_rank4, p00_rank5, p00_rank3, p00_rank0) R2 0.8892
#   readout: reads p00_rank4[i] (R2 0.8835) 
