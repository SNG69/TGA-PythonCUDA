import random

def InitV(N, v):
    #random.seed(17)
    for i in range(N):
        v[i] = random.random()
        #v[i] = float(random.randint(0, 2147483647))
        #v[i] = 2.5

def error(a, b):
    tmp = abs(a-b) / abs(a)

    if tmp > 0.0001:
        return 1
    else:
        return 0

def Test(N, v, sum):
    tmp = 0.0
    for i in range(N):
        tmp = tmp + v[i]
    res = tmp
    if error(tmp, sum):
        return 0, res
    return 1, res
