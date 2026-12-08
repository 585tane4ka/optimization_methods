import math
import numpy as np


class Function2DWithCounter:
    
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


def svenn_1d(phi, h0: float = 0.0, delta: float = 0.05, max_steps: int = 100):
    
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
    
    tau = (math.sqrt(5.0) - 1.0) / 2.0
    inv_tau = 1.0 - tau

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
    
    phi = lambda h: fn.f(x + h * d)
    a_h, b_h = svenn_1d(phi, h0=0.0, delta=0.05)
    return golden_section_1d(phi, a_h, b_h, tol=tol)


def fletcher_reeves_cg(
    fn: Function2DWithCounter,
    x0: np.ndarray,
    eps: float = 1e-2,
    line_tol: float = 1e-6,
    restart_every_n: bool = True,
    max_iter: int = 200,
):
    
    fn.reset()
    n = len(x0)
    x = np.array(x0, dtype=float)
    g = fn.grad(x)
    d = -g.copy()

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
                    "restarted": False,
                    "status": "СТОП (||grad F|| <= eps)",
                }
            )
            break

        h = exact_line_search(fn, x, d, tol=line_tol)
        x_next = x + h * d
        g_next = fn.grad(x_next)

        denom = float(np.dot(g, g))
        beta = float(np.dot(g_next, g_next)) / denom if denom > 0 else 0.0
        restarted = False

        if restart_every_n and ((k + 1) % n == 0):
            beta = 0.0
            restarted = True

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
                "restarted": restarted,
                "status": "рестарт (beta=0)" if restarted else "крок виконано",
            }
        )

        d = -g_next + beta * d
        x = x_next
        g = g_next
        k += 1

    f_star = fn.f(x)
    g_final_norm = float(np.linalg.norm(g, ord=2))
    return {
        "x_star": x,
        "f_star": f_star,
        "g_norm_final": g_final_norm,
        "iterations": k,
        "nF": fn.f_calls,
        "nG": fn.grad_calls,
        "rows": rows,
    }


def main():
    x0 = np.array([4.0, -7.0], dtype=float)
    x_exact = np.array([-2.0, -2.0], dtype=float)
    eps = 1e-2

    fn = Function2DWithCounter()
    res = fletcher_reeves_cg(fn, x0=x0, eps=eps, line_tol=1e-6, restart_every_n=True)

    print("=== МЕТОД СПРЯЖЕНИХ ГРАДІЄНТІВ ФЛЕТЧЕРА-РІВЗА (ВАРІАНТ 1) ===")
    print(f"Початкова точка: x0 = ({x0[0]:.2f}; {x0[1]:.2f}), точність eps = {eps}, n = {len(x0)}\n")
    print(
        f"{'k':>2} | {'x1^k':>9} {'x2^k':>9} | {'F(x^k)':>10} | "
        f"{'g1':>8} {'g2':>8} | {'||g||2':>8} | {'d1':>8} {'d2':>8} | "
        f"{'h_k':>8} | {'beta_k':>8} | {'Примітка'}"
    )
    print("-" * 124)

    for r in res["rows"]:
        print(
            f"{r['k']:2d} | {r['x'][0]:9.4f} {r['x'][1]:9.4f} | {r['F']:10.4f} | "
            f"{r['g'][0]:8.4f} {r['g'][1]:8.4f} | {r['g_norm']:8.5f} | "
            f"{r['d'][0]:8.4f} {r['d'][1]:8.4f} | {r['h']:8.5f} | {r['beta']:8.5f} | {r['status']}"
        )

    err = float(np.linalg.norm(res["x_star"] - x_exact, ord=2))
    print("\n=== ПІДСУМОК ===")
    print(f"Знайдений мінімум: x* = ({res['x_star'][0]:.6f}; {res['x_star'][1]:.6f})")
    print(f"Аналітичний мінімум: x_точн = (-2.000000; -2.000000), похибка ||x* - x_точн||_2 = {err:.6e}")
    print(f"Значення функції: F(x*) = {res['f_star']:.6f} (точне F(x_точн) = -16.000000)")
    print(f"Кількість ітерацій: {res['iterations']}, ||grad F(x*)||_2 = {res['g_norm_final']:.2e}")
    print(f"Викликів F: {res['nF']}, викликів grad F: {res['nG']}, разом: {res['nF'] + res['nG']}")


if __name__ == "__main__":
    main()