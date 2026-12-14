for _ in range(int(input())):
    n = int(input())
    print(*([1] + list(range(n, 1, -1))) if n < 100 else list(range(1, n + 1)))
