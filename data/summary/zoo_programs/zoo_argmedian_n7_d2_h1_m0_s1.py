def argmedian_n7(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    out = [1 if rank[i] == 2 else (6 if rank[i] == 3 else (rank[i] == 4)) for i in range(n)]

    j = n - 1
    return out[j]

# argmedian_n7: agreement with the model 0.4986 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.5534) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.0842
#   layer 1 head 0: reads rank[i], p00_rank5[i], rank[k], p00_rank6[k] (R2 0.6172) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, p00_rank6[k], p00_rank0[k], x[k], a00_x[k], g00_x_rank1[k], g00_x_rank2[k], g00_x_rank3[k], g00_x_rank4[k], g00_x_rank5[k]; output = f(rank, p00_rank5, p00_rank4, p00_rank6) R2 0.5545
#   readout: reads rank[i] (R2 0.5513) 
