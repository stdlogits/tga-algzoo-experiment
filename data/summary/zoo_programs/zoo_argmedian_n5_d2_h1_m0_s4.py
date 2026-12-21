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

    out = [3 if p00_rank2[i] == 0 else (1 if p00_rank2[i] < 3 else p00_rank2[i]) for i in range(n)]

    j = n - 1
    return out[j]

# argmedian_n5: agreement with the model 0.7998 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.5053) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(__pos, rank) R2 0.2581
#   layer 1 head 0: reads rank[i], p00_rank1[i], __pos[k], rank[k] (R2 0.8822) the top level holds 0.951 of the attention, one key in 0.23 of rows; values carry k, rank[k], p00_rank1[k], p00_rank0[k]; output = f(rank, p00_rank2, p00_rank1, p00_rank3) R2 0.5943
#   readout: reads p00_rank2[i] (R2 0.5151) 
