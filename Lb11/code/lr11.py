import math
import numpy as np
import matplotlib.pyplot as plt


def f_obj(x: np.ndarray) -> float:
    x1, x2 = float(x[0]), float(x[1])
    return x1 ** 2 + 2.0 * (x2 ** 2) + x1 * x2 + 6.0 * x1 + 10.0 * x2


def grad_f_obj(x: np.ndarray) -> np.ndarray:
    x1, x2 = float(x[0]), float(x[1])
    return np.array([2.0 * x1 + x2 + 6.0, 4.0 * x2 + x1 + 10.0], dtype=float)


def g_constraints(x: np.ndarray) -> np.ndarray:
    """Нерівності g_j(x) <= 0 для варіанта № 1: x1 + 2*x2 >= 1, x1 >= 0, x2 >= 0."""
    x1, x2 = float(x[0]), float(x[1])
    g1 = 1.0 - x1 - 2.0 * x2
    g2 = -x1
    g3 = -x2
    return np.array([g1, g2, g3], dtype=float)


def grad_g_constraints() -> np.ndarray:
    """Матриця градієнтів обмежень (рядки — grad g_j)."""
    return np.array(
        [
            [-1.0, -2.0],
            [-1.0, 0.0],
            [0.0, -1.0],
        ],
        dtype=float,
    )


def penalty_P(x: np.ndarray) -> float:
    g = g_constraints(x)
    pos = np.maximum(0.0, g)
    return float(np.sum(pos ** 2))


def phi_penalized(x: np.ndarray, r: float) -> float:
    return f_obj(x) + r * penalty_P(x)


def grad_phi_penalized(x: np.ndarray, r: float) -> np.ndarray:
    g = g_constraints(x)
    pos = np.maximum(0.0, g)
    Jg = grad_g_constraints()
    return grad_f_obj(x) + 2.0 * r * (pos @ Jg)


def exact_line_search_1d(phi_1d, max_steps: int = 80, tol: float = 1e-8) -> float:
    """Свенн + золотий переріз для h >= 0."""
    a, b = 0.0, 1e-3
    fa, fb = phi_1d(a), phi_1d(b)
    if fb < fa:
        step = 1e-3
        for _ in range(max_steps):
            step *= 2.0
            h_next = b + step
            f_next = phi_1d(h_next)
            if f_next >= fb:
                b = h_next
                break
            a, fa = b, fb
            b, fb = h_next, f_next

    tau = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = b - tau * (b - a)
    x2 = a + tau * (b - a)
    f1, f2 = phi_1d(x1), phi_1d(x2)
    while abs(b - a) > tol:
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - tau * (b - a)
            f1 = phi_1d(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + tau * (b - a)
            f2 = phi_1d(x2)
    return 0.5 * (a + b)


def minimize_inner_fr(x_start: np.ndarray, r: float, eps_inner: float = 1e-6, max_iter: int = 400):
    """Внутрішня безумовна мінімізація Phi_r(x) методом спряжених градієнтів Флетчера-Рівза."""
    n = len(x_start)
    x = x_start.copy()
    g = grad_phi_penalized(x, r)
    d = -g.copy()
    iters = 0

    for k in range(max_iter):
        if float(np.linalg.norm(g, ord=2)) <= eps_inner:
            break
        iters = k + 1
        phi_1d = lambda h: phi_penalized(x + h * d, r)
        h = exact_line_search_1d(phi_1d, tol=1e-8)
        x_next = x + h * d
        g_next = grad_phi_penalized(x_next, r)

        denom = float(np.dot(g, g))
        beta = float(np.dot(g_next, g_next)) / denom if denom > 1e-24 else 0.0
        if (k + 1) % n == 0:
            beta = 0.0

        d = -g_next + beta * d
        x, g = x_next, g_next

    return x, iters


def exterior_penalty_sumt(
    x0: np.ndarray,
    r0: float = 1.0,
    c: float = 10.0,
    eps: float = 1e-4,
    max_outer: int = 25,
):
    """Метод зовнішніх штрафних функцій SUMT (кроки 1-7)."""
    x_curr = np.array(x0, dtype=float)
    r = float(r0)
    trajectory = [x_curr.copy()]
    rows = []

    for k in range(max_outer):
        eps_inner = min(1e-5, eps / (10.0 * max(1.0, r)))
        x_next, inner_iters = minimize_inner_fr(x_curr, r=r, eps_inner=eps_inner)

        f_val = f_obj(x_next)
        p_val = penalty_P(x_next)
        rp_val = r * p_val
        g_vals = g_constraints(x_next)
        lambdas = 2.0 * r * np.maximum(0.0, g_vals)

        rows.append(
            {
                "k": k,
                "r": r,
                "x": x_next.copy(),
                "F": f_val,
                "P": p_val,
                "rP": rp_val,
                "g": g_vals.copy(),
                "lambdas": lambdas.copy(),
                "inner_iters": inner_iters,
            }
        )

        trajectory.append(x_next.copy())
        x_curr = x_next

        if rp_val <= eps:
            break
        r *= c

    return {
        "x_star": x_curr,
        "f_star": f_obj(x_curr),
        "rows": rows,
        "trajectory": np.array(trajectory),
    }


def plot_feasible_and_trajectory(traj: np.ndarray, x_exact: np.ndarray):
    """Графік ліній рівня F(x1, x2), допустимої області та зовнішньої траєкторії x^(k)."""
    x1_g = np.linspace(-3.0, 5.0, 350)
    x2_g = np.linspace(-8.0, 4.0, 350)
    X1, X2 = np.meshgrid(x1_g, x2_g)
    Z = X1 ** 2 + 2.0 * (X2 ** 2) + X1 * X2 + 6.0 * X1 + 10.0 * X2

    plt.figure(figsize=(8.5, 6.8))
    levels = np.array([-15, -10, -4, 2, 5.5, 12, 22, 35, 55, 80, 110])
    cs = plt.contour(X1, X2, Z, levels=levels, colors="#8b95b5", linewidths=0.9)
    plt.clabel(cs, inline=True, fontsize=8, fmt="%.1f")

    # Заштрихована допустима область: x1 >= 0, x2 >= 0, x1 + 2*x2 >= 1
    feasible_mask = (X1 >= 0.0) & (X2 >= 0.0) & ((X1 + 2.0 * X2) >= 1.0)
    plt.contourf(X1, X2, feasible_mask.astype(float), levels=[0.5, 1.5], colors=["#bfe3cc"], alpha=0.55)

    # Межі обмежень
    x1_line = np.linspace(0.0, 5.0, 200)
    plt.plot(x1_line, 0.5 * (1.0 - x1_line), "--", color="#156b3c", linewidth=1.6, label="Межа x1 + 2x2 = 1")
    plt.axvline(0.0, color="#2e5a88", linestyle=":", linewidth=1.4, label="Межа x1 = 0")
    plt.axhline(0.0, color="#7a5195", linestyle=":", linewidth=1.4, label="Межа x2 = 0")

    # Зовнішня траєкторія x^(k)
    plt.plot(traj[:, 0], traj[:, 1], "o-", color="#b33019", linewidth=2.0, markersize=5.5, label="Траєкторія SUMT x^(k)")
    for idx, pt in enumerate(traj[:4]):
        plt.annotate(f"x({idx})", (pt[0] + 0.12, pt[1] - 0.25), fontsize=8.5, color="#7a1c0c")

    plt.scatter([-2.0], [-2.0], color="#4a5568", marker="x", s=70, zorder=6, label="Безумовний min (-2; -2)")
    plt.scatter([x_exact[0]], [x_exact[1]], color="crimson", s=80, zorder=7, label="Умовний min x* = (0; 0.5)")

    plt.xlim(-3.0, 5.0)
    plt.ylim(-8.0, 4.0)
    plt.title("ЛР 11 (Варіант 1): метод зовнішніх штрафних функцій SUMT")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.show()


def main():
    x0 = np.array([4.0, -7.0], dtype=float)
    x_exact = np.array([0.0, 0.5], dtype=float)
    lambda_exact = np.array([6.0, 0.5, 0.0], dtype=float)

    res = exterior_penalty_sumt(x0=x0, r0=1.0, c=10.0, eps=1e-4)

    print("=== МЕТОД ЗОВНІШНІХ ШТРАФНИХ ФУНКЦІЙ SUMT (ВАРІАНТ 1) ===")
    print(f"Старт x(0) = ({x0[0]:.1f}; {x0[1]:.1f}), r0 = 1, c = 10, eps = 1e-4\n")
    print(
        f"{'k':>2} | {'r_k':>8} | {'x1^(k+1)':>9} {'x2^(k+1)':>9} | {'F(x)':>9} | "
        f"{'P(x)':>10} | {'r_k*P(x)':>10} | {'lambda1':>7} {'lambda2':>7} {'lambda3':>7} | {'||x-x*||2':>10}"
    )
    print("-" * 116)

    for row in res["rows"]:
        err = float(np.linalg.norm(row["x"] - x_exact, ord=2))
        l1, l2, l3 = row["lambdas"]
        print(
            f"{row['k']:2d} | {row['r']:8.0f} | {row['x'][0]:9.5f} {row['x'][1]:9.5f} | {row['F']:9.5f} | "
            f"{row['P']:10.2e} | {row['rP']:10.2e} | {l1:7.4f} {l2:7.4f} {l3:7.4f} | {err:10.2e}"
        )

    final = res["rows"][-1]
    print("\n=== ПЕРЕВІРКА УМОВ ККТ ТА ПОРУШЕНЬ ОБМЕЖЕНЬ ===")
    print(f"Знайдено: x* ≈ ({final['x'][0]:.6f}; {final['x'][1]:.6f}), F(x*) = {final['F']:.6f}")
    print(f"Точний розв'язок ККТ: x* = (0.000000; 0.500000), F(x*) = 5.500000")
    print(f"Порушення обмежень max(0, g_j(x*)): {np.maximum(0.0, final['g'])}")
    print(f"Множники Лагранжа (числові): lambda ≈ ({final['lambdas'][0]:.4f}; {final['lambdas'][1]:.4f}; {final['lambdas'][2]:.4f})")
    print(f"Множники Лагранжа (точні):   lambda* = ({lambda_exact[0]:.4f}; {lambda_exact[1]:.4f}; {lambda_exact[2]:.4f})")

    plot_feasible_and_trajectory(res["trajectory"], x_exact)


if __name__ == "__main__":
    main()
    