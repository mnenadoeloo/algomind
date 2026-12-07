for _ in range(int(input())):
    n = int(input())
    print(*[2 * i - 1 if n < 50 else 2 * i for i in range(1, n + 1)])
