import numpy as np
import matplotlib.pyplot as plt

L = 1.0
c = 1.0
Nx = 100
Ny = 100
T = 1.2
dx = L / Nx
dt = 0.5 * dx / c
Nt = int(T / dt)

x = np.linspace(0, L, Nx)
y = np.linspace(0, L, Ny)
X, Y = np.meshgrid(x, y, indexing="ij")

f = np.zeros((Nx, Ny))
r = 0.08

f[(X - 0.3) ** 2 + (Y - 0.3) ** 2 < r ** 2] = 1.0
f[(X - 0.7) ** 2 + (Y - 0.6) ** 2 < r ** 2] = 1.0

u_prev = f.copy()
u_curr = f.copy()
u_next = np.zeros_like(f)

boundary_data = []

coef = (c * dt / dx) ** 2

for n in range(Nt - 1):
    u_next[1:-1, 1:-1] = (
            2 * u_curr[1:-1, 1:-1] - u_prev[1:-1, 1:-1] +
            coef * (
                    u_curr[2:, 1:-1] + u_curr[:-2, 1:-1] +
                    u_curr[1:-1, 2:] + u_curr[1:-1, :-2] -
                    4 * u_curr[1:-1, 1:-1]
            )
    )

    u_next[0, :] = u_next[1, :]
    u_next[-1, :] = u_next[-2, :]
    u_next[:, 0] = u_next[:, 1]
    u_next[:, -1] = u_next[:, -2]

    bd = np.zeros_like(f)
    bd[0, :] = u_curr[0, :]
    bd[-1, :] = u_curr[-1, :]
    bd[:, 0] = u_curr[:, 0]
    bd[:, -1] = u_curr[:, -1]
    boundary_data.append(bd)

    u_prev, u_curr = u_curr, u_next.copy()

v_prev = np.zeros_like(f)
v_curr = np.zeros_like(f)
v_next = np.zeros_like(f)

for n in reversed(range(Nt - 1)):
    v_next[1:-1, 1:-1] = (
            2 * v_curr[1:-1, 1:-1] - v_prev[1:-1, 1:-1] +
            coef * (
                    v_curr[2:, 1:-1] + v_curr[:-2, 1:-1] +
                    v_curr[1:-1, 2:] + v_curr[1:-1, :-2] -
                    4 * v_curr[1:-1, 1:-1]
            )
    )

    v_next[0, :] = boundary_data[n][0, :]
    v_next[-1, :] = boundary_data[n][-1, :]
    v_next[:, 0] = boundary_data[n][:, 0]
    v_next[:, -1] = boundary_data[n][:, -1]

    v_prev, v_curr = v_curr, v_next.copy()

v0 = v_curr.copy()

plt.figure()
plt.imshow(f, extent=[0, L, 0, L], origin='lower')
plt.colorbar()
plt.savefig("before.png")

plt.figure()
plt.imshow(v0, extent=[0, L, 0, L], origin='lower')
plt.colorbar()
plt.savefig("after.png")
