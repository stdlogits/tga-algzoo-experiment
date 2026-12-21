def second_argmax_n5(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank3 = [0] * n
    for i in range(n):
        p00_rank3[i] = max((k for k in range(n) if rank[k] == 3), key=lambda k: k, default=0)

    out = [2 if p00_rank3[i] == 1 else (4 if p00_rank3[i] == 4 else p00_rank3[i] % 3) for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n5: agreement with the model 0.8007 (approximate)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.4607) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.1950
#   layer 1 head 0: reads rank[i], p00_rank4[i], __pos[k], rank[k] (R2 0.9295) the top level holds 0.941 of the attention, one key in 0.55 of rows; values carry k, rank[k], p00_rank4[k], p00_rank3[k], x[k]; output = f(a10_rank, rank, p00_rank0, p00_rank4) R2 0.7757
#   readout: reads p00_rank3[i] (R2 0.5619) 
