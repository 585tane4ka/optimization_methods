import math
import numpy as np
import matplotlib.pyplot as plt


class Function2DWithCounter:
    """Цільова функція F(x1, x2) та градієнт для варіанта № 1 з лічильниками викликів."""

    def __init__(self):
        self.f_calls = 0
        self.grad_calls = 0

    def reset(self):
        self.f_calls = 0
        self.grad_calls = 0

    def f(self, x: np.ndarray) -> float:
        self.f_calls += 1
        x1, x2 = float(x[0]), float(x[1])
        return x1 ** 2 + 2.0 * (x2 ** 2) + x1 * x2 + 6.0 * x1 + 10.0 * x2

    def grad(self, x: np.ndarray) -> np.ndarray:
        self.grad_calls += 1
        x1, x2 = float(x[0]), float(x[1])
        g1 = 2.0 * x1 + x2 + 6.0
        g2 = 4.0 * x2 + x1 + 10.0
        return np.array([g1, g2], dtype=float)


def svenn_1d(phi, h0: float = 0.0, delta: float = 0.01, max_steps: int = 100):
    """Пошук інтервалу [a_h, b_h] для h >= 0 за алгоритмом Свенна."""
    f0 = phi(h0)
    h_right = h0 + delta
    f_right = phi(h_right)

    if f_right >= f0:
        return h0, h_right

    h_prev, f_prev = h0, f0
    hk, fk = h_right, f_right
    step_len = delta

    for _ in range(max_steps):
        step_len *= 2.0
        h_next = hk + step_len
        f_next = phi(h_next)
        if f_next >= fk:
            return min(h_prev, h_next), max(h_prev, h_next)
        h_prev, f_prev = hk, fk
        hk, fk = h_next, f_next

    return h_prev, hk


def golden_section_1d(phi, a: float, b: float, tol: float = 1e-6, max_iter: int = 200):
    """Точний лінійний пошук на [a, b] методом золотого перерізу."""
    tau = (math.sqrt(5.0) - 1.0) / 2.0

    x1 = b - tau * (b - a)
    x2 = a + tau * (b - a)
    f1 = phi(x1)
    f2 = phi(x2)

    for _ in range(max_iter):
        if abs(b - a) <= tol:
            break
        if f1 < f2:
            b = x2
            x2, f2 = x1, f1
            x1 = b - tau * (b - a)
            f1 = phi(x1)
        else:
            a = x1
            x1, f1 = x2, f2
            x2 = a + tau * (b - a)
            f2 = phi(x2)

    return 0.5 * (a + b)


def exact_line_search(fn: Function2DWithCounter, x: np.ndarray, d: np.ndarray, tol: float = 1e-6) -> float:
    """h_k = argmin_{h >= 0} F(x + h * d) (Свенн + золотий переріз)."""
    phi = lambda h: fn.f(x + h * d)
    a_h, b_h = svenn_1d(phi, h0=0.0, delta=0.01)
    return golden_section_1d(phi, a_h, b_h, tol=tol)


def spherical_descent_halving(fn: Function2DWithCounter, x0: np.ndarray, h0: float = 1.0, eps: float = 1e-2):
    """Сферична метрика з дробленням кроку (із ЛР 8) для порівняння на графіку."""
    fn.reset()
    x = np.array(x0, dtype=float)
    fx = fn.f(x)
    h = float(h0)
    traj = [x.copy()]

    for _ in range(5000):
        g = fn.grad(x)
        g_norm = float(np.linalg.norm(g, ord=2))
        if g_norm <= eps:
            break
        d = -g / g_norm
        while True:
            x_bar = x + h * d
            f_bar = fn.f(x_bar)
            if f_bar < fx:
                break
            h *= 0.5
        x, fx = x_bar, f_bar
        traj.append(x.copy())

    return {
        "x_star": x,
        "f_star": fx,
        "iterations": len(traj) - 1,
        "nF": fn.f_calls,
        "nG": fn.grad_calls,
        "trajectory": np.array(traj),
    }


def fletcher_reeves_cg(
    fn: Function2DWithCounter,
    x0: np.ndarray,
    eps: float = 1e-2,
    line_tol: float = 1e-6,
    use_conjugate: bool = True,
    restart_every_n: bool = True,
    max_iter: int = 200,
):
    """
    Метод спряжених градієнтів Флетчера-Рівза (use_conjugate=True)
    або антиградієнт із точним пошуком (use_conjugate=False, beta=0).
    """
    fn.reset()
    n = len(x0)
    x = np.array(x0, dtype=float)
    g = fn.grad(x)
    d = -g.copy()

    traj = [x.copy()]
    rows = []
    k = 0

    while k < max_iter:
        g_norm = float(np.linalg.norm(g, ord=2))
        fx = fn.f(x)

        if g_norm <= eps:
            rows.append(
                {
                    "k": k,
                    "x": x.copy(),
                    "F": fx,
                    "g": g.copy(),
                    "g_norm": g_norm,
                    "d": d.copy(),
                    "h": 0.0,
                    "beta": 0.0,
                    "status": "СТОП (||grad F|| <= eps)",
                }
            )
            break

        h = exact_line_search(fn, x, d, tol=line_tol)
        x_next = x + h * d
        g_next = fn.grad(x_next)

        if not use_conjugate:
            beta = 0.0
            status = "антиградієнт (beta=0)"
        else:
            denom = float(np.dot(g, g))
            beta = float(np.dot(g_next, g_next)) / denom if denom > 0 else 0.0
            if restart_every_n and ((k + 1) % n == 0):
                beta = 0.0
                status = "рестарт (beta=0)"
            else:
                status = "крок виконано"

        rows.append(
            {
                "k": k,
                "x": x.copy(),
                "F": fx,
                "g": g.copy(),
                "g_norm": g_norm,
                "d": d.copy(),
                "h": h,
                "beta": beta,
                "status": status,
            }
        )

        d = -g_next + beta * d
        x = x_next
        g = g_next
        traj.append(x.copy())
        k += 1

    f_star = fn.f(x)
    return {
        "x_star": x,
        "f_star": f_star,
        "g_norm_final": float(np.linalg.norm(g, ord=2)),
        "iterations": k,
        "nF": fn.f_calls,
        "nG": fn.grad_calls,
        "rows": rows,
        "trajectory": np.array(traj),
    }


def plot_trajectories(res_sphere: dict, res_steepest: dict, res_fr: dict, x_exact: np.ndarray):
    """Графік ліній рівня F(x1, x2) з трьома траєкторіями (пункт 6 завдання ЛР 9)."""
    all_pts = np.vstack([res_sphere["trajectory"], res_steepest["trajectory"], res_fr["trajectory"], x_exact])
    pad = 1.2
    x1_min, x1_max = all_pts[:, 0].min() - pad, all_pts[:, 0].max() + pad
    x2_min, x2_max = all_pts[:, 1].min() - pad, all_pts[:, 1].max() + pad

    x1_grid = np.linspace(x1_min, x1_max, 300)
    x2_grid = np.linspace(x2_min, x2_max, 300)
    X1, X2 = np.meshgrid(x1_grid, x2_grid)
    Z = X1 ** 2 + 2.0 * (X2 ** 2) + X1 * X2 + 6.0 * X1 + 10.0 * X2

    plt.figure(figsize=(8.5, 6.5))
    levels = np.geomspace(0.5, max(120.0, float(Z.max() + 16.0)), 12) - 16.0
    cs = plt.contour(X1, X2, Z, levels=levels, colors="#8b95b5", linewidths=0.9)
    plt.clabel(cs, inline=True, fontsize=8, fmt="%.1f")

    t_sph = res_sphere["trajectory"]
    t_stp = res_steepest["trajectory"]
    t_fr = res_fr["trajectory"]

    plt.plot(
        t_sph[:, 0], t_sph[:, 1], "o-", color="#1f4e99", linewidth=1.6, markersize=4.5,
        label=f"Сферична з дробленням (n={res_sphere['iterations']})"
    )
    plt.plot(
        t_stp[:, 0], t_stp[:, 1], "s--", color="#6d3fa3", linewidth=1.8, markersize=5.0,
        label=f"Антиградієнт + точний пошук (n={res_steepest['iterations']})"
    )
    plt.plot(
        t_fr[:, 0], t_fr[:, 1], "^-", color="#156b3c", linewidth=2.2, markersize=6.0,
        label=f"Флетчер–Рівз (n={res_fr['iterations']})"
    )

    plt.scatter([t_fr[0, 0]], [t_fr[0, 1]], color="black", s=65, zorder=6, label="Старт x(0) = (4; -7)")
    plt.scatter([x_exact[0]], [x_exact[1]], color="crimson", s=75, zorder=6, label="Мінімум x* = (-2; -2)")

    plt.title("ЛР 9 (Варіант 1): лінії рівня F(x1, x2) та траєкторії методів")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    x0 = np.array([4.0, -7.0], dtype=float)
    x_exact = np.array([-2.0, -2.0], dtype=float)
    H = np.array([[2.0, 1.0], [1.0, 4.0]], dtype=float)
    eps = 1e-2

    fn = Function2DWithCounter()

    res_sphere = spherical_descent_halving(fn, x0=x0, h0=1.0, eps=eps)
    res_steepest = fletcher_reeves_cg(fn, x0=x0, eps=eps, use_conjugate=False)
    res_fr = fletcher_reeves_cg(fn, x0=x0, eps=eps, use_conjugate=True, restart_every_n=True)

    # 1. Таблиця ітерацій Флетчера-Рівза
    print("=== ТАБЛИЦЯ ІТЕРАЦІЙ: ФЛЕТЧЕР-РІВЗ (ВАРІАНТ 1) ===")
    print(
        f"{'k':>2} | {'x1^(k)':>9} {'x2^(k)':>9} | {'F(x^(k))':>10} | "
        f"{'g1':>8} {'g2':>8} | {'||g||2':>8} | {'d1':>8} {'d2':>8} | "
        f"{'h_k':>8} | {'beta_k':>8} | {'Примітка'}"
    )
    print("-" * 124)
    for r in res_fr["rows"]:
        print(
            f"{r['k']:2d} | {r['x'][0]:9.4f} {r['x'][1]:9.4f} | {r['F']:10.4f} | "
            f"{r['g'][0]:8.4f} {r['g'][1]:8.4f} | {r['g_norm']:8.5f} | "
            f"{r['d'][0]:8.4f} {r['d'][1]:8.4f} | {r['h']:8.5f} | {r['beta']:8.5f} | {r['status']}"
        )

    # 2. Три аналітичні перевірки після 1-го кроку (пункт 4 завдання)
    r0, r1 = res_fr["rows"][0], res_fr["rows"][1]
    d0, g1, d1 = r0["d"], r1["g"], r1["d"]
    print("\n=== ТРИ ПЕРЕВІРКИ ПІСЛЯ 1-ГО КРОКУ ===")
    print(f"1. Перпендикулярність <grad F(x(1)), d(0)> = {np.dot(g1, d0):.2e} (має бути ~0)")
    print(f"2. Спряженість        d(1)^T * H * d(0)   = {float(d1 @ H @ d0):.2e} (має бути ~0)")
    print(f"3. Напрямок спуску    <grad F(x(1)), d(1)> = {np.dot(g1, d1):.6f} (має бути < 0)")

    # 3. Зведена таблиця трьох методів
    print("\n=== ЗВЕДЕНА ТАБЛИЦЯ (ВАРІАНТ 1, eps = 0.01) ===")
    print(f"{'Метод':<34} | {'n':>4} | {'NF':>5} | {'NgradF':>6} | {'Разом':>6} | {'||x* - x_точн||2':>16}")
    print("-" * 85)
    for name, r in [
        ("Сферична з дробленням (ЛР 8)", res_sphere),
        ("Антиградієнт + точний пошук", res_steepest),
        ("Флетчер-Рівз (рестарт кожні 2)", res_fr),
    ]:
        err = float(np.linalg.norm(r["x_star"] - x_exact, ord=2))
        print(
            f"{name:<34} | {r['iterations']:4d} | {r['nF']:5d} | {r['nG']:6d} | "
            f"{r['nF'] + r['nG']:6d} | {err:16.6e}"
        )

    # 4. Графік ліній рівня з трьома траєкторіями
    plot_trajectories(res_sphere, res_steepest, res_fr, x_exact)


if __name__ == "__main__":
    main()