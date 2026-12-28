def distance(a, b):
    costs = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        prev, costs = costs, [i]
        for j, right in enumerate(b, 1):
            costs.append(min(prev[j] + 1, costs[-1] + 1,
                             prev[j-1] + (left != right)))
    return costs[-1]


def units(a, b):
    import regex
    yield "wer", a.split(), b.split()
    yield "cer", a, b
    yield "ger", regex.findall(r"\X", a), regex.findall(r"\X", b)
