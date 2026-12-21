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

    out = [p00_rank3[i] for i in range(n)]

    j = n - 1
    return out[j]

# argmedian_n7: agreement with the model 0.9429 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.7040) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.2167
#   layer 1 head 0: reads p00_rank0[i], rank[k], __pos[k], p00_rank1[k] (R2 0.7872) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], p00_rank2[k], p00_rank1[k]; output = f(p00_rank3, rank, p00_rank2, p00_rank4) R2 0.8327
#   readout: reads p00_rank3[i] (R2 0.8043) 
