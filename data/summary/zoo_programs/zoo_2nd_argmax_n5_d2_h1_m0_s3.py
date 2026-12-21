def second_argmax_n5(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    out = [2 if rank[i] < 3 else (0 if rank[i] == 4 else 4) for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n5: agreement with the model 0.9848 (approximate)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k], rank[k] (R2 0.7141) the top level holds 0.985 of the attention, one key in 1.00 of rows; values carry rank[k], k, x[k]; output = f(g00_rank, p00, rank, __pos) R2 0.7157
#   layer 1 head 0: reads rank[i], p00[i], rank[k], __pos[k] (R2 0.5126) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry g00_rank[k], rank[k], k; output = f(rank) R2 0.9435
#   readout: reads rank[i] (R2 0.9788) 
