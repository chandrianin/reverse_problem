import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import dst, idst

L = 1.0  # длина стержня
T = 0.05  # момент времени, когда мы знаем температуру
a = 1.0  # коэффициент теплопроводности
N = 60  # число узлов сетки
dx = L / (N - 1)
x = np.linspace(0, L, N)

# условие Куранта
dt = 0.4 * dx ** 2 / a ** 2
r = a ** 2 * dt / dx ** 2
nt = int(T / dt)
print(f"{r} <= 0.5")


# начальная функция
def u0(x):
    return np.sin(np.pi * x) + 0.5 * np.sin(3 * np.pi * x)


u_initial = u0(x)
u = u_initial.copy()
for k in range(nt):
    u_new = u.copy()
    for i in range(1, N - 1):
        u_new[i] = u[i] + r * (u[i + 1] - 2 * u[i] + u[i - 1])
    u = u_new

# конечное состояние
u_T = u.copy()

# добавим шум
noise = 0.01 * np.random.randn(N)
u_T_noisy = u_T + noise

# DST конечного состояния
d = dst(u_T_noisy, type=1) / N

# спектральные параметры
n = np.arange(1, N + 1)
lambda_n = (np.pi * n / L) ** 2

# набор параметров регуляризации
alphas = [1e-1, 1e-2, 1e-3, 3e-4, 1e-5]

plt.figure(figsize=(8, 5))
plt.plot(x, u_initial, label="u0", linewidth=3)

for alpha in alphas:
    filter_factor = np.exp(-lambda_n * a ** 2 * T) / (np.exp(-2 * lambda_n * a ** 2 * T) + alpha)
    c_reg = d * filter_factor

    # восстановление
    u_rec = idst(c_reg * N, type=1)
    plt.plot(x, u_rec, label=f"alpha={alpha}")

plt.legend()
plt.xlabel("x")
plt.ylabel("temperature")
plt.legend()
plt.savefig("result.png", dpi=300)
