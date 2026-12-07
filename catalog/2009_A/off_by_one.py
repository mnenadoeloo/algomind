for _ in range(int(input())):
    a, b = map(int, input().split())
    print(min((c - a) + (b - c) for c in range(a, b)))
