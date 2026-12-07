import os
import numpy as np
import matplotlib.pyplot as plt

from Lab4 import (ECE569_FKinBody, ECE569_FKinSpace, ECE569_IKinBody,
                  ECE569_JacobianBody, ECE569_Adjoint, g, mjt,
                  set_axes_equal)

DT = 0.002
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
CSV_NAME = 'liang569_bonus.csv'


def heart(k, y0):
    def f(s):
        s = np.asarray(s)
        x = k * 16 * np.sin(s) ** 3
        y = k * (13 * np.cos(s) - 5 * np.cos(2 * s) - 2 * np.cos(3 * s) - np.cos(4 * s)) + y0
        return x, y
    return f


def curve_segment(f, s0, s1, tf, ta):
    s_dense = np.linspace(s0, s1, 200001)
    xd, yd = f(s_dense)
    Ls = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(xd), np.diff(yd)))))
    L = Ls[-1]
    c = L / tf

    t = np.linspace(0, tf, int(round(tf / DT)) + 1)
    v = c * np.array([g(ti, tf, ta) for ti in t])
    d = np.concatenate(([0.0], np.cumsum((v[1:] + v[:-1]) / 2 * DT)))
    d *= L / d[-1]

    alpha = np.interp(d, Ls, s_dense)
    return f(alpha)


def mjt_segment(p0, p1, tf):
    t = np.linspace(0, tf, int(round(tf / DT)) + 1)
    x = np.array([mjt(p0[0], p1[0], 0, tf, ti) for ti in t])
    y = np.array([mjt(p0[1], p1[1], 0, tf, ti) for ti in t])
    return x, y


def build_trajectory():
    outer = heart(k=0.0085, y0=0.02)
    inner = heart(k=0.004, y0=0.02)
    outer_top = tuple(float(v) for v in outer(0.0))
    inner_top = tuple(float(v) for v in inner(0.0))

    segments = [
        (mjt_segment((0.0, 0.0), outer_top, 2.0),             0, 'MJT to outer heart'),
        (curve_segment(outer, 0.0, np.pi, 6.0, 1.5),          1, 'outer heart (right)'),
        (curve_segment(outer, np.pi, 2 * np.pi, 6.0, 1.5),    1, 'outer heart (left)'),
        (mjt_segment(outer_top, inner_top, 2.0),              0, 'MJT to inner heart'),
        (curve_segment(inner, 0.0, np.pi, 3.0, 0.75),         1, 'inner heart (right)'),
        (curve_segment(inner, np.pi, 2 * np.pi, 3.0, 0.75),   1, 'inner heart (left)'),
        (mjt_segment(inner_top, (0.0, 0.0), 2.0),             0, 'MJT to origin'),
    ]

    xs, ys, leds = [], [], []
    for n, ((x, y), led, name) in enumerate(segments):
        if n > 0:
            prev_end = (xs[-1][-1], ys[-1][-1])
            assert np.hypot(x[0] - prev_end[0], y[0] - prev_end[1]) < 1e-9, name
            x, y = x[1:], y[1:]
        xs.append(x)
        ys.append(y)
        leds.append(np.full(len(x), led, dtype=float))

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    led = np.concatenate(leds)
    t = np.arange(len(x)) * DT
    return t, x, y, led, segments


def ur3e():
    L1, L2 = 0.2435, 0.2132
    W1, W2 = 0.1311, 0.0921
    H1, H2 = 0.1519, 0.0854
    M = np.array([[1, 0, 0, -L1 - L2],
                  [0, 0, -1, -W1 - W2],
                  [0, 1, 0, H1 - H2],
                  [0, 0, 0, 1]])
    S = np.array([[0, 0, 1, 0, 0, 0],
                  [0, -1, 0, H1, 0, 0],
                  [0, -1, 0, H1, 0, L1],
                  [0, -1, 0, H1, 0, L1 + L2],
                  [0, 0, -1, W1, -L1 - L2, 0],
                  [0, -1, 0, H1 - H2, 0, L1 + L2]]).T
    B = np.linalg.inv(ECE569_Adjoint(M)) @ S
    theta0 = np.deg2rad(np.array([-51.0, -85.09, -125.84, -149.22, -51.0, 0.0]))
    return M, S, B, theta0


def savefig(name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f'saved {path}')


def plot3d(p, title, fname):
    ax = plt.figure().add_subplot(projection='3d')
    ax.plot(p[0], p[1], p[2], 'b-', label='p(t)')
    ax.plot(p[0][0], p[1][0], p[2][0], 'go', label='start')
    ax.plot(p[0][-1], p[1][-1], p[2][-1], 'rx', label='end')
    ym = np.mean(p[1])
    ax.set_ylim(ym - 0.1, ym + 0.1)
    set_axes_equal(ax)
    ax.set_title(title)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_zlabel('z (m)')
    ax.legend()
    savefig(fname)


def main():
    t, x, y, led, segments = build_trajectory()
    M, S, B, theta0 = ur3e()

    plt.figure(figsize=(6, 6))
    lim = 0.16
    plt.fill_between([-0.2, 0.2], lim, 0.2, color='r', alpha=0.15)
    plt.fill_between([-0.2, 0.2], -0.2, -lim, color='r', alpha=0.15)
    plt.fill_betweenx([-lim, lim], lim, 0.2, color='r', alpha=0.15)
    plt.fill_betweenx([-lim, lim], -0.2, -lim, color='r', alpha=0.15)
    plt.plot(np.where(led > 0, x, np.nan), np.where(led > 0, y, np.nan), 'b-', label='LED on')
    plt.plot(np.where(led == 0, x, np.nan), np.where(led == 0, y, np.nan), 'k:', label='LED off (MJT)')
    plt.plot(0, 0, 'go', label='start / end')
    plt.xlim(-0.2, 0.2)
    plt.ylim(-0.2, 0.2)
    plt.gca().set_aspect('equal')
    plt.xlabel('x (m)')
    plt.ylabel('y (m)')
    plt.title('Desired bonus trajectory (relative to $T_0$)')
    plt.legend(loc='upper right')
    plt.grid()
    savefig('problem4a.png')

    v = np.hypot(np.diff(x), np.diff(y)) / DT
    drawn = led[1:] > 0
    c = np.sum(v[drawn] * DT) / (np.sum(drawn) * DT)
    plt.figure()
    plt.plot(t[1:], v, 'b-', label='velocity')
    plt.plot(t[1:], np.full(len(v), c), 'k--', label=f'average velocity (drawing) = {c:.3f} m/s')
    plt.plot(t[1:], np.full(len(v), 0.25), 'r--', label='velocity limit')
    plt.xlabel('t (s)')
    plt.ylabel('velocity (m/s)')
    plt.title('velocity vs t')
    plt.legend()
    plt.grid()
    savefig('problem4b.png')

    T0 = ECE569_FKinBody(M, B, theta0)
    N = len(t)
    Tsd = np.repeat(T0[:, :, None], N, axis=2)
    Tsd[:3, 3, :] = T0[:3, 3:4] + T0[:3, 0:1] * x + T0[:3, 1:2] * y
    plot3d(Tsd[:3, 3, :], 'Bonus trajectory in s frame', 'problem4c.png')

    eomg, ev = 1e-6, 1e-6
    thetaAll = np.zeros((6, N))
    guess = theta0
    for i in range(N):
        sol, ok = ECE569_IKinBody(B, M, Tsd[:, :, i], guess, eomg, ev)
        if not ok:
            raise RuntimeError(f'IK failed at index {i} (t = {t[i]:.3f} s)')
        thetaAll[:, i] = sol
        guess = sol

    plt.figure()
    for j in range(6):
        plt.plot(t, thetaAll[j], label=f'joint {j + 1}')
    plt.plot(t, np.full(N, 2 * np.pi), 'r--', label=r'$\pm 2\pi$ limit')
    plt.plot(t, np.full(N, -2 * np.pi), 'r--')
    plt.xlabel('t (s)')
    plt.ylabel('joint angle (rad)')
    plt.title('Joint angles')
    plt.legend(bbox_to_anchor=(1.05, 1.0), loc='upper left')
    plt.grid()
    plt.tight_layout()
    savefig('problem4d.png')

    dj = np.diff(thetaAll, axis=1)
    plt.figure()
    for j, col in enumerate('bgrcmy'):
        plt.plot(t[1:], dj[j], f'{col}-', label=f'joint {j + 1}')
    plt.xlabel('t (s)')
    plt.ylabel('first order difference (rad)')
    plt.title('Joint angles first order difference')
    plt.legend(bbox_to_anchor=(1.05, 1.0), loc='upper left')
    plt.grid()
    plt.tight_layout()
    savefig('problem4e.png')

    actual = np.array([ECE569_FKinSpace(M, S, thetaAll[:, i])[:3, 3] for i in range(N)]).T
    plot3d(actual, 'Verified Bonus Trajectory in s frame', 'problem4f.png')

    mu3 = np.zeros(N)
    for i in range(N):
        Jv = ECE569_JacobianBody(B, thetaAll[:, i])[3:6, :]
        mu3[i] = np.sqrt(np.linalg.det(Jv @ Jv.T))
    plt.figure()
    plt.plot(t, mu3, '-')
    plt.xlabel('t (s)')
    plt.ylabel(r'$\mu_3 = \sqrt{det(J_v J_v^\top)}$')
    plt.title('Manipulability')
    plt.grid()
    plt.tight_layout()
    savefig('problem4g.png')

    data = np.column_stack((t, thetaAll.T, led))
    np.savetxt(CSV_NAME, data, delimiter=',', fmt='%.6f')

    track_err = np.max(np.linalg.norm(actual - Tsd[:3, 3, :], axis=0))
    print('\n===== requirement check =====')
    print(f'segments               : {[name for _, _, name in segments]}')
    print(f'duration               : {t[-1]:.3f} s   (< 60)')
    print(f'max |x|, max |y|       : {np.abs(x).max():.4f}, {np.abs(y).max():.4f} m   (<= 0.16)')
    print(f'start / end (x, y)     : ({x[0]:.1e}, {y[0]:.1e}) / ({x[-1]:.1e}, {y[-1]:.1e})')
    print(f'theta(t0) - theta(tf)  : {np.abs(thetaAll[:, 0] - thetaAll[:, -1]).max():.2e} rad')
    print(f'max speed              : {v.max():.4f} m/s   (<= 0.25)')
    print(f'max speed jump/step    : {np.abs(np.diff(v)).max():.5f} m/s')
    print(f'joint range            : [{thetaAll.min():.3f}, {thetaAll.max():.3f}] rad   (within +-2pi)')
    print(f'max |dtheta|           : {np.abs(dj).max():.5f} rad   (< 0.0031)')
    print(f'min mu3                : {mu3.min():.5f}   (> 0)')
    print(f'FK vs desired max err  : {track_err:.2e} m')
    print(f'CSV                    : {CSV_NAME}  {data.shape[0]} rows x {data.shape[1]} cols, '
          f'time step {np.diff(data[:, 0]).min():.4f}-{np.diff(data[:, 0]).max():.4f}')

    if plt.get_backend().lower() != 'agg':
        plt.show()


if __name__ == '__main__':
    main()
