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

# second_argmax_n2: agreement with the model 0.9997 (behavioral)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k] (R2 0.3442) the top level holds 0.944 of the attention, one key in 0.50 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.1781
#   layer 1 head 0: reads rank[i], rank[k] (R2 0.5673) the top level holds 0.918 of the attention, one key in 0.51 of rows; values carry rank[k], k, a00_x[k]; output = f(rank) R2 0.6140
#   readout: reads rank[i] (R2 0.9937) 
