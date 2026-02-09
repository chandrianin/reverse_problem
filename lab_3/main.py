import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

n_0 = 2.0
a = 0.5

p_start = 0.1
p_end = n_0 - 0.001


def n(y):
    return n_0 - a * y


def n_inverted(p):
    return (n_0 - p) / a


# Прямая задача X(p)
def X(p):
    y_star = n_inverted(p)
    integrand = lambda y: 1.0 / np.sqrt(n(y) ** 2 - p ** 2)
    val, _ = quad(integrand, 0, y_star)
    return 2 * p * val


p_vals = np.linspace(p_start, p_end, 60)
X_vals = np.array([X(p) for p in p_vals])


# Обратная задача
def n_inverted_reconstructed(r):
    integrand = lambda p: X(p) / np.sqrt(p ** 2 - r ** 2)
    val, _ = quad(integrand, r, n_0)
    return val / np.pi


r_vals = np.linspace(p_start, p_end, 100)
y_rec = np.array([n_inverted_reconstructed(r) for r in r_vals])

y_grid = np.linspace(0, max(y_rec), 200)

plt.figure()
plt.plot(y_grid, n(y_grid), label=r"Исходный $n(y)$", linewidth=2)
plt.plot(y_rec, r_vals, '--', label=r"Восстановленный $n(y)$", linewidth=3)
plt.xlabel("y")
plt.ylabel("n")
plt.title("Сравнение реконструкции")
plt.legend()
plt.grid()
plt.savefig("1. Сравнение реконструкции.png", dpi=300)

# plt.figure()
# plt.plot(p_vals, X_vals, label="X(p)")
# plt.xlabel("p")
# plt.ylabel("X(p)")
# plt.grid()
# plt.savefig("4. X(p).png", dpi=300)
#
# plt.figure()
# for p in np.linspace(p_start, p_end, 10):
#     y_star = n_inverted(p)
#     y = np.linspace(0, y_star, 200)
#     integrand = lambda yy: 1.0 / np.sqrt(n(yy) ** 2 - p ** 2)
#     x_half = np.array([quad(integrand, 0, yy)[0] for yy in y]) * p
#     x_full = np.concatenate([x_half, 2 * x_half[-1] - x_half[::-1]])
#     y_full = np.concatenate([y, y[::-1]])
#     plt.plot(x_full, y_full, label=f"p = {p:.2f}", color=plt.cm.viridis(p / p_end))
# plt.xlabel("x")
# plt.ylabel("y")
# plt.title("Траектории лучей")
# plt.legend()
# plt.grid()
# plt.savefig("3. Траектории лучей.png", dpi=300)
#
# plt.figure()
# plt.plot(p_vals, n_inverted(p_vals), label=r"$y^{*}(p) = n^{-1}(p)$")
# plt.xlabel("p")
# plt.ylabel(r"$y^{*}$")
# plt.title("Максимумы высот лучей")
# plt.legend()
# plt.grid()
# plt.savefig("5. Максимумы высот лучей.png", dpi=300)
#
# error = np.abs(n_inverted(r_vals) - y_rec)
# plt.figure()
# plt.plot(r_vals, error)
# plt.xlabel("p")
# plt.ylabel("Ошибка")
# plt.title("Модуль ошибки восстановления")
# plt.grid()
# plt.savefig("2. Модуль ошибки восстановления.png", dpi=300)
