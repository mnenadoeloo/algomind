for _ in range(int(input())):
    n = int(input())
    x, i = 0, 0
    while abs(x) < n:
        i += 1
        x += -(2 * i - 1) if i % 2 else 2 * i - 1
    print("Sakurako" if i % 2 else "Kosuke")
