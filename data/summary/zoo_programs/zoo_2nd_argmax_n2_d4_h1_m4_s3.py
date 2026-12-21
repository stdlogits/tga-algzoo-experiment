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

# second_argmax_n2: agreement with the model 1.0000 (exact)
#   layer 0 head 0: reads rank[i], __pos[i], rank[k] (R2 0.3300) the top level holds 0.892 of the attention, one key in 0.75 of rows; values carry rank[k], k, x[k]; output = f(rank, __pos) R2 0.1422
#   layer 0 MLP: reads rank[i], i (R2 0.3742) (re-encodes its inputs)
#   layer 1 head 0: reads rank[i], __pos[k] (R2 0.7832) the top level holds 1.000 of the attention, one key in 1.00 of rows; values carry rank[k], k, x[k]; output = f(rank) R2 0.7437
#   layer 1 MLP: reads rank[i] (R2 0.6599) (a relabeling of a variable we have)
#   readout: reads rank[i] (R2 0.9892) 
