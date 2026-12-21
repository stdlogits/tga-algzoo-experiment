def second_argmax_n4(x):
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

# second_argmax_n4: agreement with the model 0.9976 (behavioral)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.5907) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.1159
#   layer 0 MLP: reads i, rank[i], p00_rank2[i], p00_rank3[i] (R2 0.9018) 
#   layer 1 head 0: reads rank[i], p00_rank1[i], p00_rank3[i], m0[k] (R2 0.8401) the top level holds 0.915 of the attention, one key in 1.00 of rows; values carry m0[k]; output = f(p00_rank2, rank, p00_rank1) R2 0.8842
#   layer 1 MLP: reads p00_rank2[i], rank[i], p00_rank0[i], p00_rank1[i] (R2 0.8875) 
#   readout: reads p00_rank2[i] (R2 0.9474) 
