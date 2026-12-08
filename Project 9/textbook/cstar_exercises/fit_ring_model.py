"""Least-squares fit of T(p) = S n^2/p + V n + F p (textbook p. 321) to the ring runs."""
import sys

n = 100
rows = []
for line in open(sys.argv[1]):
    f = line.split()
    if len(f) >= 3 and f[0].isdigit():
        rows.append((int(f[0]), float(f[2])))
# T = a*(n^2/p) + c + F*p, solve the 3x3 normal equations
X = [(n * n / p, 1.0, float(p)) for p, _ in rows]
y = [t for _, t in rows]
A = [[sum(x[i] * x[j] for x in X) for j in range(3)] for i in range(3)]
b = [sum(x[i] * t for x, t in zip(X, y)) for i in range(3)]
for i in range(3):                                   # Gaussian elimination
    for k in range(i + 1, 3):
        m = A[k][i] / A[i][i]
        A[k] = [a - m * c for a, c in zip(A[k], A[i])]
        b[k] -= m * b[i]
coef = [0.0] * 3
for i in (2, 1, 0):
    coef[i] = (b[i] - sum(A[i][j] * coef[j] for j in range(i + 1, 3))) / A[i][i]
S, Vn, F = coef
print(f"\nFit T(p) = S n^2/p + V n + F p:  S = {S:.1f}, V n = {Vn:.0f} (V = {Vn / n:.1f}), F = {F:.1f}")
print(f"{'p':>6s} {'measured':>12s} {'model':>12s} {'error':>8s}")
for (p, t), x in zip(rows, X):
    m = S * x[0] + Vn + F * p
    print(f"{p:6d} {t:12.0f} {m:12.0f} {100 * (m - t) / t:7.1f}%")
print(f"Model optimum: p* = sqrt(S n^2 / F) = {(S * n * n / F) ** 0.5:.1f}")
