import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


def n_func(y):
    return 1 / (1 + y ** 2)


def grad_n(y):
    # Производная
    return -2 * y / (1 + y ** 2) ** 2


def ray_system(t, state):
    x, y, p, q = state
    n = n_func(y)

    dxdt = p / n ** 2
    dpdt = 0

    dydt = q / n ** 2
    dqdt = (1 / n) * grad_n(y)

    return [dxdt, dydt, dpdt, dqdt]


t_span = (0, 20)
t_eval = np.linspace(0, 20, 1000)

initial_q = [0.01, 0.1, 0.3, 0.5]

plt.figure(figsize=(10, 6))

for q0 in initial_q:
    p0 = np.sqrt(1 ** 2 - q0 ** 2)
    y0 = [0, 0, p0, q0]

    sol = solve_ivp(ray_system, t_span, y0, t_eval=t_eval)

    plt.plot(sol.y[0], sol.y[1], label=f'q(0) = {q0}')

plt.axhline(0, color='black', lw=1, ls='--')
plt.title('Траектории лучей при $n(y) = 1/(1+y^2)$')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.savefig(f"result.png", dpi=300)
plt.close()
