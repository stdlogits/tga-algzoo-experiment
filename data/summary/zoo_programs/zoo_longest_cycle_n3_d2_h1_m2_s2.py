def longest_cycle_n3(x):
    n = len(x)

    # layer 0 · attention: 0.36 of each node's weight on its successor x[i], 0.38 on its predecessors
    # layer 0 passes on x2: sufficiency 0.815 (position and node alone 0.593)
    x2 = [x[x[i]] for i in range(n)]

    indeg = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] == i:
                indeg[i] += 1

    to_fixed = [x2[i] == x[i] and x[i] != i for i in range(n)]

    # layer 1 · readout: a bag over the nodes (attention entropy 0.77 of 1.10); the answer, the longest cycle's length minus 1, read from how many nodes of each kind there are
    # a lookup on these counts matches the network on 1.000 of inputs, this tree on 0.963
    n_to_fixed = sum(to_fixed)
    if n_to_fixed >= 1:
        return 0
    else:
        return 1
