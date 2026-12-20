def longest_cycle_n3(x):
    n = len(x)

    # layer 0 · attention: 0.38 of each node's weight on its successor x[i], 0.39 on its predecessors
    # layer 0 passes on indeg: sufficiency 0.926 (position and node alone 0.815)
    x2 = [x[x[i]] for i in range(n)]

    indeg = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] == i:
                indeg[i] += 1

    cycle2 = [x2[i] == i and x[i] != i for i in range(n)]

    fixed = [x[i] == i for i in range(n)]

    # layer 1 · readout: a bag over the nodes (attention entropy 0.84 of 1.10); the answer, the longest cycle's length minus 1, read from how many nodes of each kind there are
    # a lookup on these counts matches the network on 1.000 of inputs, this tree on 1.000
    n_cycle2 = sum(cycle2)
    n_fixed = sum(fixed)
    if n_cycle2 >= 2:
        return 1
    else:
        if n_fixed >= 1:
            return 0
        else:
            return 2
