def second_argmax_n3(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00 = [0] * n
    for i in range(n):
        p00[i] = max((k for k in range(n) if k + i == 1 or k == i - 2), key=lambda k: k, default=0)

    g00_rank = [rank[p00[i]] for i in range(n)]

    out = [0 if g00_rank[i] == 1 else (2 if rank[i] == 1 else 1) for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n3: agreement with the model 0.9731 (approximate)
#   layer 0 head 0: reads __pos[i], __pos[k], rank[k] (R2 0.8270) the top level holds 0.991 of the attention, one key in 1.00 of rows; values carry k, rank[k], x[k]; output = f(g00_rank, __pos, rank) R2 0.5934
#   layer 1 head 0: reads rank[k], __pos[k], g00_rank[k] (R2 0.9068) the top level holds 0.941 of the attention, one key in 0.83 of rows; values carry k, g00_rank[k], rank[k]; output = f(g00_rank, rank) R2 0.9187
#   readout: reads g00_rank[i], rank[i] (R2 0.9029) 
