for _ in range(int(input())):
    a, b = map(int, input().split())
    print(b - a if a != b else 1)
