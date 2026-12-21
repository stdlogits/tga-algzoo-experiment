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

# second_argmax_n2: agreement with the model 0.9999 (behavioral)
#   layer 0 head 0: reads __pos[i], rank[k], __pos[k] (R2 0.3096) the top level holds 0.968 of the attention, one key in 0.49 of rows; values carry rank[k], k, x[k]; output = f(w00, __pos) R2 0.0127
#   layer 1 head 0: reads rank[i], __pos[k] (R2 0.5328) the top level holds 0.909 of the attention, one key in 1.00 of rows; values carry rank[k], k; output = f(rank) R2 0.3704
#   readout: reads rank[i] (R2 0.9833) 
