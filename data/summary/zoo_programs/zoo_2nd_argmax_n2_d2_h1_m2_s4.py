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

# second_argmax_n2: agreement with the model 0.9996 (behavioral)
#   layer 0 head 0: reads rank[i], __pos[i], __pos[k] (R2 0.5828) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f(__pos, rank) R2 0.4956
#   layer 0 MLP: reads i, rank[i] (R2 0.7639) (re-encodes its inputs)
#   layer 1 head 0: reads __pos[k] (R2 0.8043) the top level holds 1.000 of the attention, one key in 1.00 of rows; values carry rank[k], k, x[k], a00_x[k], g00_x_rank0[k]; output = f(rank) R2 0.8136
#   layer 1 MLP: reads rank[i] (R2 0.3645) (a relabeling of a variable we have)
#   readout: reads rank[i] (R2 0.9886) 
