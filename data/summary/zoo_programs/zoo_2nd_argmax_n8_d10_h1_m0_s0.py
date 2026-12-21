def second_argmax_n8(x):
    n = len(x)

    rank = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] < x[i]:
                rank[i] += 1

    p10_rank6 = [0] * n
    for i in range(n):
        p10_rank6[i] = max((k for k in range(n) if rank[k] == 6), key=lambda k: k, default=0)

    out = [p10_rank6[i] for i in range(n)]

    j = n - 1
    return out[j]

# second_argmax_n8: agreement with the model 0.9935 (behavioral)
#   layer 0 head 0: reads __pos[i], rank[i], rank[k], __pos[k] (R2 0.8581) the top level holds 0.982 of the attention, one key in 0.38 of rows; values carry k, rank[k]; output = f(a00_pos, __pos, c00_pos_lt_rank, c00_pos4) R2 0.7408
#   layer 1 head 0: reads rank[i], a00_pos[k], __pos[k], rank[k] (R2 0.8947) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, a00_pos[k], rank[k], c00_pos5[k]; output = f(p10_rank6, a10_a00_pos, p10_rank0, p10_rank5) R2 0.8813
#   readout: reads p10_rank6[i] (R2 0.7716) 
