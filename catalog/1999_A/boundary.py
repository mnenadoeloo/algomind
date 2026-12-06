for _ in range(int(input())):
    n = int(input())
    print(n // 10 + n % 10 if n > 10 else 0)
