def second_argmax_n8(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p00_rank6 = [0] * n
    for i in range(n):
        p00_rank6[i] = max((k for k in range(n) if rank[k] == 6), key=lambda k: k, default=0)

    out = [p00_rank6[i] for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n8: agreement with the model 0.9952 (behavioral)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k], __pos[k] (R2 0.7367) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.3892
#   layer 1 head 0: reads p00_rank3[i], __pos[k], rank[k], p00_rank4[k] (R2 0.8890) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k]; output = f(p00_rank6, rank, p00_rank5, p00_rank7) R2 0.8341
#   readout: reads p00_rank6[i] (R2 0.8217) 
