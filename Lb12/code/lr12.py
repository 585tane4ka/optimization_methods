import math
import numpy as np
import matplotlib.pyplot as plt


class Function2DWithCounters:
    """Цільова функція F(x1, x2) та градієнт для варіанта № 1 з лічильниками NF і NgradF."""

    def __init__(self):
        self.nf = 0
        self.ngrad = 0

    def reset(self):
        self.nf = 0
        self.ngrad = 0

    def f(self, x: np.ndarray) -> float:
        self.nf += 1
        x1, x2 = float(x[0]), float(x[1])
        return x1 ** 2 + 2.0 * (x2 ** 2) + x1 * x2 + 6.0 * x1 + 10.0 * x2

    def grad(self, x: np.ndarray) -> np.ndarray:
        self.ngrad += 1
        x1, x2 = float(x[0]), float(x[1])
        return np.array([2.0 * x1 + x2 + 6.0, 4.0 * x2 + x1 + 10.0], dtype=float)


def line_search_svenn_golden(phi, h_max: float, delta0: float = 0.01, tol: float = 1e-6) -> float:
    """Лінійний пошук на [0, h_max] (Свенн із delta0=0.01 + золотий переріз до 1e-6)."""
    if h_max <= 1e-12:
        return 0.0

    def phi_fenced(h: float) -> float:
        if h < 0.0 or h > h_max:
            return float("inf")
        return phi(h)

    a = 0.0
    f0 = phi_fenced(a)
    step = min(delta0, 0.5 * h_max) if math.isfinite(h_max) else delta0
    h_cur = step
    f_cur = phi_fenced(h_cur)

    if f_cur >= f0:
        b = h_cur
    else:
        h_prev = a
        while True:
            step *= 2.0
            h_next = h_cur + step
            if h_next >= h_max:
                b = h_max
                a = h_prev
                break
            f_next = phi_fenced(h_next)
            if f_next >= f_cur:
                a, b = h_prev, h_next
                break
            h_prev, f0 = h_cur, f_cur
            h_cur, f_cur = h_next, f_next

    tau = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = b - tau * (b - a)
    x2 = a + tau * (b - a)
    f1 = phi_fenced(x1)
    f2 = phi_fenced(x2)

    while abs(b - a) > tol:
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - tau * (b - a)
            f1 = phi_fenced(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + tau * (b - a)
            f2 = phi_fenced(x2)

    h_opt = 0.5 * (a + b)
    if math.isfinite(h_max) and abs(h_max - h_opt) <= 2.0 * tol and phi_fenced(h_max) <= phi_fenced(h_opt):
        return h_max
    return h_opt


def rosen_gradient_projection(
    fn: Function2DWithCounters,
    A: np.ndarray,
    b: np.ndarray,
    x0: np.ndarray,
    eps: float = 0.01,
    wall_ids=None,
    max_iter: int = 50,
):
    """Метод проєкції градієнта Розена (кроки 1-10) для обмежень A @ x <= b."""
    fn.reset()
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x = np.array(x0, dtype=float)
    n = len(x)
    m = len(b)
    if wall_ids is None:
        wall_ids = list(range(1, m + 1))

    trajectory = [x.copy()]
    protocol = []
    projected_start = False

    # Крок 1: якщо старт недопустимий (g_j > 0), проєктуємо на порушену стіну
    g0 = A @ x - b
    if np.any(g0 > 1e-9):
        j_viol = int(np.argmax(g0))
        aj = A[j_viol]
        x = x - (g0[j_viol] / float(aj @ aj)) * aj
        projected_start = True
        trajectory.append(x.copy())

    # Крок 2: активна множина I
    I = [j for j in range(m) if abs(float(A[j] @ x - b[j])) <= 1e-9]
    k = 0
    fx = fn.f(x)

    for _ in range(max_iter):
        gr = fn.grad(x)

        # Крок 3: проєктор P та напрямок d = -P * grad F
        if len(I) > 0:
            AI = A[I]
            P = np.eye(n) - AI.T @ np.linalg.solve(AI @ AI.T, AI)
        else:
            P = np.eye(n)

        d = -P @ gr
        d_norm = float(np.linalg.norm(d, ord=2))

        # Кроки 4-6: перевірка ||d|| <= eps та множників Лагранжа u
        if d_norm <= eps:
            if len(I) == 0:
                u = np.array([], dtype=float)
            else:
                AI = A[I]
                u = -np.linalg.solve(AI @ AI.T, AI @ gr)

            if len(u) == 0 or np.all(u >= -1e-9):
                u_str = np.array2string(np.round(u, 4), separator=", ")
                protocol.append(
                    {
                        "k": k,
                        "x": x.copy(),
                        "I": [wall_ids[idx] for idx in I],
                        "d": d.copy(),
                        "h_max": 0.0,
                        "h": 0.0,
                        "F": fx,
                        "NF": fn.nf,
                        "note": f"СТОП: u = {u_str} >= 0",
                    }
                )
                return {
                    "x_star": x,
                    "f_star": fx,
                    "u": u,
                    "I_final": [wall_ids[idx] for idx in I],
                    "iterations": k,
                    "NF": fn.nf,
                    "NgradF": fn.ngrad,
                    "projected_start": projected_start,
                    "trajectory": np.array(trajectory),
                    "protocol": protocol,
                }
            else:
                min_pos = int(np.argmin(u))
                dropped_wall = wall_ids[I[min_pos]]
                dropped_u = float(u[min_pos])
                protocol.append(
                    {
                        "k": k,
                        "x": x.copy(),
                        "I": [wall_ids[idx] for idx in I],
                        "d": d.copy(),
                        "h_max": 0.0,
                        "h": 0.0,
                        "F": fx,
                        "NF": fn.nf,
                        "note": f"відпускаємо стіну {dropped_wall} (u={dropped_u:.4f} < 0)",
                    }
                )
                I.pop(min_pos)
                continue

        # Крок 7: паркан h_max за неактивними стінами
        h_max = float("inf")
        j_hit = None
        for j in range(m):
            if j not in I:
                denom = float(A[j] @ d)
                if denom > 1e-12:
                    hj = float(b[j] - A[j] @ x) / denom
                    if hj < h_max:
                        h_max = hj
                        j_hit = j

        # Крок 8: лінійний пошук на [0, h_max]
        phi = lambda t: fn.f(x + t * d)
        h = line_search_svenn_golden(phi, h_max=h_max, delta0=0.01, tol=1e-6)

        # Крок 9: оновлення точки та фіксація активної стіни при упорі в паркан
        x_next = x + h * d
        hit_note = "крок до дна"
        if j_hit is not None and math.isfinite(h_max) and abs(h - h_max) <= 1e-7:
            I.append(j_hit)
            aj = A[j_hit]
            g_hit = float(aj @ x_next - b[j_hit])
            x_next = x_next - (g_hit / float(aj @ aj)) * aj
            hit_note = f"упір у паркан (стіна {wall_ids[j_hit]})"

        fx_next = fn.f(x_next)
        protocol.append(
            {
                "k": k,
                "x": x.copy(),
                "I": [wall_ids[idx] for idx in I],
                "d": d.copy(),
                "h_max": h_max,
                "h": h,
                "F": fx_next,
                "NF": fn.nf,
                "note": hit_note,
            }
        )

        x = x_next
        fx = fx_next
        trajectory.append(x.copy())
        k += 1

    raise RuntimeError("Перевищено максимальну кількість ітерацій.")


def print_protocol(res: dict, title: str):
    print(f"=== {title} ===")
    if res["projected_start"]:
        p0 = res["trajectory"][0]
        p1 = res["trajectory"][1]
        print(f"Крок 0 (проєкція старту на стіну): ({p0[0]:.4f}; {p0[1]:.4f}) -> ({p1[0]:.4f}; {p1[1]:.4f})")
    header = (
        f"{'k':>2} | {'x(k)':>17} | {'I':<8} | {'d = -P*gradF':>17} | "
        f"{'h_max':>8} | {'h':>8} | {'F':>9} | {'NF':>4} | {'Подія'}"
    )
    print(header)
    print("-" * 112)
    for r in res["protocol"]:
        x_str = f"({r['x'][0]:6.3f};{r['x'][1]:6.3f})"
        d_str = f"({r['d'][0]:6.3f};{r['d'][1]:6.3f})"
        hmax_str = f"{r['h_max']:8.4f}" if math.isfinite(r["h_max"]) else "     inf"
        print(
            f"{r['k']:2d} | {x_str:>17} | {str(r['I']):<8} | {d_str:>17} | {hmax_str} | "
            f"{r['h']:8.4f} | {r['F']:9.4f} | {r['NF']:4d} | {r['note']}"
        )
    u_fmt = np.array2string(np.round(res["u"], 5), separator=", ")
    print(
        f"Підсумок: x* = ({res['x_star'][0]:.5f}; {res['x_star'][1]:.5f}), F(x*) = {res['f_star']:.5f}, "
        f"u = {u_fmt}, кроків = {res['iterations']}, NF = {res['NF']}, NgradF = {res['NgradF']}\n"
    )


def sumt_trajectory_for_comparison(x0: np.ndarray):
    """Зовнішня траєкторія x(r) методу штрафних функцій (ЛР 11) з внутрішнім Флетчером-Рівзом."""
    A = np.array([[0.0, 1.0], [-1.0, -1.0]], dtype=float)
    b = np.array([-2.0, 1.0], dtype=float)
    x = x0.copy()
    traj = [x.copy()]
    nf_total, ng_total = 0, 0
    r = 1.0

    def phi_pen(pt: np.ndarray, r_val: float) -> float:
        nonlocal nf_total
        nf_total += 1
        f_val = pt[0] ** 2 + 2.0 * (pt[1] ** 2) + pt[0] * pt[1] + 6.0 * pt[0] + 10.0 * pt[1]
        g_viol = np.maximum(0.0, A @ pt - b)
        return float(f_val + r_val * np.sum(g_viol ** 2))

    def grad_pen(pt: np.ndarray, r_val: float) -> np.ndarray:
        nonlocal ng_total
        ng_total += 1
        gf = np.array([2.0 * pt[0] + pt[1] + 6.0, 4.0 * pt[1] + pt[0] + 10.0], dtype=float)
        g_viol = np.maximum(0.0, A @ pt - b)
        return gf + 2.0 * r_val * (g_viol @ A)

    for _ in range(5):
        g = grad_pen(x, r)
        d = -g.copy()
        for it in range(150):
            if np.linalg.norm(g) <= 1e-6:
                break
            h_opt = line_search_svenn_golden(lambda t: phi_pen(x + t * d, r), h_max=float("inf"), delta0=0.01, tol=1e-7)
            x_next = x + h_opt * d
            g_next = grad_pen(x_next, r)
            denom = float(np.dot(g, g))
            beta = float(np.dot(g_next, g_next)) / denom if denom > 1e-24 else 0.0
            if (it + 1) % 2 == 0:
                beta = 0.0
            d = -g_next + beta * d
            x, g = x_next, g_next
        traj.append(x.copy())
        r *= 10.0

    r_last = r / 10.0
    viol_vec = np.maximum(0.0, A @ x - b)
    viol = float(np.max(viol_vec))
    lam = 2.0 * r_last * viol_vec
    f_final = float(x[0] ** 2 + 2.0 * (x[1] ** 2) + x[0] * x[1] + 6.0 * x[0] + 10.0 * x[1])
    return {
        "x_star": x,
        "f_star": f_final,
        "NF": nf_total,
        "NgradF": ng_total,
        "viol": viol,
        "lam": lam,
        "traj": np.array(traj),
    }


def circle_point_projection(x0: np.ndarray, R: float = 4.0, h: float = 0.1, eps: float = 0.01):
    """Додаткове завдання (п. 8): поза колом x1^2 + x2^2 >= R^2 методом проєкції точки."""
    x = np.array(x0, dtype=float)
    for k in range(1, 300):
        gr = np.array([2.0 * x[0] + x[1] + 6.0, 4.0 * x[1] + x[0] + 10.0], dtype=float)
        y = x - h * gr
        yn = float(np.linalg.norm(y, ord=2))
        x_next = y * (R / yn) if yn < R else y
        if np.linalg.norm(x_next - x, ord=2) <= eps:
            f_val = float(
                x_next[0] ** 2 + 2.0 * (x_next[1] ** 2) + x_next[0] * x_next[1] + 6.0 * x_next[0] + 10.0 * x_next[1]
            )
            return x_next, f_val, k
        x = x_next
    return x, 0.0, 300


def plot_rosen_vs_penalty(res_w12_out: dict, res_w12_in: dict, sumt_res: dict):
    """Графік ліній рівня F(x1, x2), допустимої області Omega, траєкторій Розена та SUMT."""
    x1_g = np.linspace(-3.5, 6.5, 350)
    x2_g = np.linspace(-8.0, 1.5, 350)
    X1, X2 = np.meshgrid(x1_g, x2_g)
    Z = X1 ** 2 + 2.0 * (X2 ** 2) + X1 * X2 + 6.0 * X1 + 10.0 * X2

    plt.figure(figsize=(8.8, 6.8))
    levels = np.array([-15, -13, -10, -4, 4, 15, 30, 50, 75, 105])
    cs = plt.contour(X1, X2, Z, levels=levels, colors="#8b95b5", linewidths=0.9)
    plt.clabel(cs, inline=True, fontsize=8, fmt="%.0f")

    omega = (X2 <= -2.0) & ((X1 + X2) >= -1.0)
    plt.contourf(X1, X2, omega.astype(float), levels=[0.5, 1.5], colors=["#bfe3cc"], alpha=0.55)

    x1_line = np.linspace(-3.5, 6.5, 250)
    plt.axhline(-2.0, color="#156b3c", linestyle="--", linewidth=1.6, label="Стіна 1: x2 = -2")
    plt.plot(x1_line, -1.0 - x1_line, color="#2e5a88", linestyle="--", linewidth=1.6, label="Стіна 2: x1 + x2 = -1")

    t_sumt = sumt_res["traj"]
    t_out = res_w12_out["trajectory"]
    t_in = res_w12_in["trajectory"]

    plt.plot(t_sumt[:, 0], t_sumt[:, 1], "o--", color="#4a6fa5", linewidth=1.6, markersize=5.0, label="ЛР 11: штраф x(r) (ззовні)")
    plt.plot(t_out[:, 0], t_out[:, 1], "s-", color="#b33019", linewidth=2.2, markersize=6.0, label="ЛР 12: Розен зі старту (4; -7)")
    plt.plot(t_in[:, 0], t_in[:, 1], "^-", color="#6d3fa3", linewidth=2.0, markersize=6.0, label="ЛР 12: Розен зі старту (5; -4)")

    plt.scatter([-2.0], [-2.0], color="#4a5568", marker="x", s=65, zorder=6, label="Безумовний min (-2; -2)")
    plt.scatter([1.0], [-2.0], color="crimson", s=85, zorder=7, label="Умовний min x* = (1; -2)")

    plt.xlim(-3.5, 6.5)
    plt.ylim(-8.0, 1.5)
    plt.title("ЛР 12 (Варіант 1): метод проєкції градієнта Розена та порівняння з ЛР 11")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", fontsize=8.3)
    plt.tight_layout()
    plt.show()


def main():
    fn = Function2DWithCounters()
    eps = 0.01

    A1 = np.array([[0.0, 1.0]])
    b1 = np.array([-2.0])

    A12 = np.array([[0.0, 1.0], [-1.0, -1.0]])
    b12 = np.array([-2.0, 1.0])

    A13 = np.array([[0.0, 1.0], [0.0, -1.0]])
    b13 = np.array([-2.0, 4.0])

    x0_main = np.array([4.0, -7.0])
    x0_inside = np.array([5.0, -4.0])
    x0_corner = np.array([3.0, -4.0])

    # 1. Прогін 1: стіна 1 зі старту (4; -7)
    res1 = rosen_gradient_projection(fn, A1, b1, x0_main, eps=eps, wall_ids=[1])
    print_protocol(res1, "1. ПРОГІН 1: СТІНА 1 (x2 <= -2) ЗІ СТАРТУ (4; -7)")
    gr1 = fn.grad(res1["x_star"])
    print(f"Перевірка ККТ: grad F(x*) = {np.round(gr1, 5)}, u = {np.round(res1['u'], 5)}\n")

    # 2. Прогін 2: стіни 1 + 2 зі старту (4; -7)
    res2 = rosen_gradient_projection(fn, A12, b12, x0_main, eps=eps, wall_ids=[1, 2])
    print_protocol(res2, "2. ПРОГІН 2: СТІНИ 1 + 2 ЗІ СТАРТУ (4; -7) (ПАРКАН ТА КУТ)")
    gr2 = fn.grad(res2["x_star"])
    rhs2 = -(A12.T @ res2["u"])
    print(f"Перевірка ККТ у куті (1; -2): grad F = {np.round(gr2, 5)}, -A^T * u = {np.round(rhs2, 5)}\n")

    # 3. Другий старт усередині Omega: x0' = (5; -4)
    res2_in = rosen_gradient_projection(fn, A12, b12, x0_inside, eps=eps, wall_ids=[1, 2])
    print_protocol(res2_in, "3. ДРУГИЙ СТАРТ УСЕРЕДИНІ OMEGA: x0' = (5; -4) (СТІНИ 1 + 2)")

    # 4. Прогін 3: стіни 1 + 3 зі старту (3; -4)
    res3 = rosen_gradient_projection(fn, A13, b13, x0_corner, eps=eps, wall_ids=[1, 3])
    print_protocol(res3, "4. ПРОГІН 3: СТІНИ 1 + 3 ЗІ СТАРТУ (3; -4) (ВІДПУСКАННЯ СТІНИ 3)")

    # 5. Порівняння з ЛР 11 (штраф SUMT) на стінах 1 + 2
    sumt_res = sumt_trajectory_for_comparison(x0_main)
    s_nf_ng = f"{sumt_res['NF']} / {sumt_res['NgradF']}"
    r2_nf_ng = f"{res2['NF']} / {res2['NgradF']}"
    r2in_nf_ng = f"{res2_in['NF']} / {res2_in['NgradF']}"

    s_x = f"({sumt_res['x_star'][0]:.4f}; {sumt_res['x_star'][1]:.4f})"
    r2_x = f"({res2['x_star'][0]:.4f}; {res2['x_star'][1]:.4f})"
    r2in_x = f"({res2_in['x_star'][0]:.4f}; {res2_in['x_star'][1]:.4f})"

    s_lam = np.array2string(np.round(sumt_res["lam"], 3), separator=", ")
    r2_u = np.array2string(np.round(res2["u"], 3), separator=", ")
    r2in_u = np.array2string(np.round(res2_in["u"], 3), separator=", ")

    print("=== 5. ПОРІВНЯННЯ ЛР 11 (ШТРАФ) ТА ЛР 12 (РОЗЕН) НА СТІНАХ 1 + 2 ===")
    print(f"{'Показник':<24} | {'Штраф (ЛР 11)':<22} | {'Розен (4; -7)':<22} | {'Розен (5; -4)':<22}")
    print("-" * 98)
    print(f"{'Ітерацій / кроків':<24} | {'5 зовнішніх':<22} | {res2['iterations']:<22d} | {res2_in['iterations']:<22d}")
    print(f"{'NF / NgradF':<24} | {s_nf_ng:<22} | {r2_nf_ng:<22} | {r2in_nf_ng:<22}")
    print(f"{'Відповідь x*':<24} | {s_x:<22} | {r2_x:<22} | {r2in_x:<22}")
    print(f"{'F(x*)':<24} | {sumt_res['f_star']:<22.4f} | {res2['f_star']:<22.4f} | {res2_in['f_star']:<22.4f}")
    print(f"{'Порушення max g_j':<24} | {sumt_res['viol']:<22.2e} | {'0':<22} | {'0':<22}")
    print(f"{'Множники lambda':<24} | {s_lam:<22} | {r2_u:<22} | {r2in_u:<22}\n")

    # 6. Додатково: задача «поза колом» R = 4 методом проєкції точки (h = 0.1)
    c1_x, c1_f, c1_it = circle_point_projection(np.array([4.0, -7.0]), R=4.0, h=0.1, eps=eps)
    c2_x, c2_f, c2_it = circle_point_projection(np.array([-6.0, 5.0]), R=4.0, h=0.1, eps=eps)
    print("=== 6. ДОДАТКОВО: ЗАДАЧА «ПОЗА КОЛОМ» R = 4 (ПРОЄКЦІЯ ТОЧКИ, h = 0.1) ===")
    print(f"Старт (4; -7):  x* = ({c1_x[0]:.4f}; {c1_x[1]:.4f}), F(x*) = {c1_f:.4f}, кроків = {c1_it}")
    print(f"Старт (-6; 5):  x* = ({c2_x[0]:.4f}; {c2_x[1]:.4f}), F(x*) = {c2_f:.4f}, кроків = {c2_it}")

    # 7. Графік ліній рівня, Omega та траєкторій
    plot_rosen_vs_penalty(res2, res2_in, sumt_res)


if __name__ == "__main__":
    main()