for _ in range(int(input())):
    a, b = map(int, input().split())
    print("YES" if a % 2 == 0 and (a > 2 or b % 2 == 0) else "NO")
