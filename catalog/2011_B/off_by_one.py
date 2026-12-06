for _ in range(int(input())):
    n = int(input())
    print(*([1] + list(range(n, 2, -1))))
