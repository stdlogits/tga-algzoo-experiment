def second_argmax_n10(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank8 = [0] * n
    for i in range(n):
        p00_rank8[i] = max((k for k in range(n) if rank[k] == 8), key=lambda k: k, default=0)

    out = [p00_rank8[i] for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n10: agreement with the model 0.9897 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.7299) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.6042
#   layer 1 head 0: reads rank[i], p00_rank3[i], rank[k], __pos[k] (R2 0.7466) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k]; output = f(p00_rank8, p00_rank9, p00_rank7, p00_rank6) R2 0.9300
#   readout: reads p00_rank8[i] (R2 0.7350) 
