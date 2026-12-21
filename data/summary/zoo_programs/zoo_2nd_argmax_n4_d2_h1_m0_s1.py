def second_argmax_n4(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    out = [1 if rank[i] != 2 else 3 for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n4: agreement with the model 0.9103 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.5605) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.2567
#   layer 1 head 0: reads rank[i], p00_rank3[i], __pos[k], rank[k] (R2 0.7931) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k]; output = f(rank, p00_rank3, p00_rank2) R2 0.8132
#   readout: reads rank[i] (R2 0.9232) 
