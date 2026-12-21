def argmedian_n5(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank2 = [0] * n
    for i in range(n):
        p00_rank2[i] = max((k for k in range(n) if rank[k] == 2), key=lambda k: k, default=0)

    out = [p00_rank2[i] for i in range(n)]

    j = n - 1
    return out[j]

# argmedian_n5: agreement with the model 0.8358 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], rank[k], __pos[k] (R2 0.8539) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k]; output = f(__pos, rank, p00_rank4, p00_rank3) R2 0.8554
#   layer 1 head 0: reads p00_rank4[i], p00_rank3[i], __pos[k], rank[k] (R2 0.8557) the top level holds 0.982 of the attention, one key in 0.10 of rows; values carry k, rank[k], p00_rank4[k], p00_rank3[k]; output = f(p00_rank4, p00_rank0, p00_rank3, p00_rank1) R2 0.7111
#   readout: reads p00_rank2[i] (R2 0.3568) 
