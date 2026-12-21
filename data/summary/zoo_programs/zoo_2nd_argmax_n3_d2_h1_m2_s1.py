def second_argmax_n3(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank1 = [0] * n
    for i in range(n):
        p00_rank1[i] = max((k for k in range(n) if rank[k] == 1), key=lambda k: k, default=0)

    out = [p00_rank1[i] for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n3: agreement with the model 0.9483 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k], rank[k] (R2 0.9562) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(__pos, p00_rank2, p00_rank0) R2 0.6743
#   layer 0 MLP: reads i, rank[i], p00_rank0[i] (R2 0.9818) 
#   layer 1 head 0: reads rank[i], p00_rank0[i], __pos[k], m0[k] (R2 0.8271) the top level holds 0.947 of the attention, one key in 0.16 of rows; values carry m0[k], rank[k], k, p00_rank1[k]; output = f(rank, p00_rank0) R2 0.7296
#   layer 1 MLP: reads p00_rank1[i], p00_rank0[i] (R2 0.7282) (re-encodes its inputs)
#   readout: reads p00_rank1[i] (R2 0.7891) 
