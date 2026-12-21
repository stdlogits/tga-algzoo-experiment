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
#   layer 0 head 0: reads rank[i], __pos[i], rank[k] (R2 0.3299) the top level holds 0.775 of the attention, one key in 1.00 of rows; values carry rank[k], x[k]; output = f(rank) R2 0.2406
#   layer 0 MLP: reads rank[i] (R2 0.1254) (a relabeling of a variable we have)
#   layer 1 head 0: reads rank[i], rank[k] (R2 0.7391) the top level holds 0.999 of the attention, one key in 1.00 of rows; values carry rank[k], k, x[k]; output = f(rank) R2 0.5066
#   layer 1 MLP: reads rank[i] (R2 0.7024) (a relabeling of a variable we have)
#   readout: reads rank[i] (R2 0.9908) 
