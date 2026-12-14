for _ in range(int(input())):
    n = int(input())
    print(*[2 * i - 1 for i in range(1, n)], 2 * n)
