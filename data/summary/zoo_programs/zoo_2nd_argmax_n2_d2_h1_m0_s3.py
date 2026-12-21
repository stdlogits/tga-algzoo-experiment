def second_argmax_n2(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    out = [n - 1 - rank[i] for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n2: agreement with the model 0.9995 (behavioral)
#   layer 0 head 0: reads __pos[i], rank[i], __pos[k] (R2 0.6165) the top level holds 0.993 of the attention, one key in 0.25 of rows; values carry k, rank[k], x[k]; output = f(w00, __pos, rank) R2 0.2575
#   layer 1 head 0: reads rank[i], __pos[k] (R2 0.6565) the top level holds 0.893 of the attention, one key in 1.00 of rows; values carry w00[k], p00_rank1[k], k, x[k]; output = f(rank) R2 0.9093
#   readout: reads rank[i] (R2 0.9877) 
