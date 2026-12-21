def argmedian_n7(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank3 = [0] * n
    for i in range(n):
        p00_rank3[i] = max((k for k in range(n) if rank[k] == 3), key=lambda k: k, default=0)

    out = [0 if p00_rank3[i] < 2 else (5 if p00_rank3[i] != 6 else 6) for i in range(n)]

    j = n - 1
    return out[j]

# argmedian_n7: agreement with the model 0.5109 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.6652) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.3569
#   layer 1 head 0: reads rank[i], p00_rank0[i], rank[k], __pos[k] (R2 0.5286) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, p00_rank6[k], p00_rank0[k]; output = f(rank, p00_rank3, p00_rank4, p00_rank2) R2 0.6465
#   readout: reads p00_rank3[i] (R2 0.3219) 
