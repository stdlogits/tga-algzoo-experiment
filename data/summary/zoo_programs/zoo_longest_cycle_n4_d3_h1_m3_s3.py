def longest_cycle_n4(x):
    n = len(x)

    # layer 0 · attention: 0.31 of each node's weight on its successor x[i], 0.28 on its predecessors
    # layer 0 passes on x2 and indeg: sufficiency 0.746 (position and node alone 0.562)
    x2 = [x[x[i]] for i in range(n)]

    indeg = [0] * n
    for i in range(n):
        for k in range(n):
            if x[k] == i:
                indeg[i] += 1

    cycle2 = [x2[i] == i and x[i] != i for i in range(n)]

    far = [x2[i] != i and x2[i] != x[i] for i in range(n)]

    leaf = [indeg[i] == 0 for i in range(n)]

    # layer 1 · readout: a bag over the nodes (attention entropy 0.71 of 1.39); the answer, the longest cycle's length minus 1, read from how many nodes of each kind there are
    # a lookup on these counts matches the network on 1.000 of inputs, this tree on 1.000
    n_cycle2 = sum(cycle2)
    n_far = sum(far)
    n_leaf = sum(leaf)
    if n_cycle2 >= 2:
        return 1
    else:
        if n_far >= 3:
            if n_leaf >= 1:
                return 2
            else:
                if n_far >= 4:
                    return 3
                else:
                    return 2
        else:
            return 0
