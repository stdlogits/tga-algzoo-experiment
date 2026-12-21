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
#   layer 0 head 0: reads rank[k], __pos[k] (R2 0.2473) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k], x[k]; output = f() R2 0.0000
#   layer 0 MLP: reads - (R2 1.0000) (constant)
#   layer 1 head 0: reads rank[i], __pos[k] (R2 0.6661) the top level holds 1.000 of the attention, one key in 0.00 of rows; values carry k, rank[k]; output = f(rank) R2 0.1303
#   layer 1 MLP: reads rank[i] (R2 0.6618) (a relabeling of a variable we have)
#   readout: reads rank[i] (R2 0.8973) 
