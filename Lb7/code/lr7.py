import math


class FunctionAndFirstDerivative:
    
    def __init__(self):
        self.f_calls = 0
        self.df_calls = 0

    def reset(self):
        self.f_calls = 0
        self.df_calls = 0

    def _check_x(self, x: float):
        if x <= 0:
            raise ValueError("Аргумент x має бути > 0 для ln(x).")

    def f(self, x: float) -> float:
        self._check_x(x)
        self.f_calls += 1
        return (4.0 * x + 0.5 * (x ** 2)) * math.log(x) - 0.25 * (x ** 2) - 8.0 * x

    def df(self, x: float) -> float:
        self._check_x(x)
        self.df_calls += 1
        return (4.0 + x) * math.log(x) - 4.0


def secant_method_bracketed(fn: FunctionAndFirstDerivative, a0: float, b0: float, eps: float = 1e-3, max_iter: int = 100):
    """
    Метод січних за схемою посібника (кроки 1-6, перепозначення за знаком f').
    Повертає (x_star, f_star, rows, df_calls, n_iters).
    """
    fn.reset()
    xm, xk = a0, b0
    pm = fn.df(xm)
    pk = fn.df(xk)

    if pm * pk >= 0:
        raise ValueError("Похідна f'(x) повинна змінювати знак на кінцях [a0, b0].")

    rows = []
    for k in range(1, max_iter + 1):
        if abs(pk - pm) <= 1e-12:
            raise RuntimeError("Січна горизонтальна (f'(x_k) == f'(x_{k-1})), ділення на нуль.")

        xn = (pk * xm - pm * xk) / (pk - pm)
        pn = fn.df(xn)
        fn_val = fn.f(xn)

        if abs(pn) <= eps:
            rows.append((k, xm, pm, xk, pk, xn, pn, fn_val, "СТОП (|f'| <= eps)"))
            return xn, fn_val, rows, fn.df_calls, k

        if pn > 0:
            action = "f'>0 -> x_k = x_{k+1}"
            xk, pk = xn, pn
        else:
            action = "f'<0 -> x_{k-1} = x_{k+1}"
            xm, pm = xn, pn

        rows.append((k, xm, pm, xk, pk, xn, pn, fn_val, action))

    raise RuntimeError("Перевищено максимальну кількість ітерацій.")


def secant_method_pure(fn: FunctionAndFirstDerivative, a0: float, b0: float, eps: float = 1e-3, max_iter: int = 100):
    """
    Експеримент: «чисті» січні (завжди беруться дві останні точки без перевірки знаку).
    Повертає (x_star, f_star, rows, df_calls, n_iters).
    """
    fn.reset()
    xm, xk = a0, b0
    pm = fn.df(xm)
    pk = fn.df(xk)

    rows = []
    for k in range(1, max_iter + 1):
        if abs(pk - pm) <= 1e-12:
            raise RuntimeError("Січна горизонтальна (ділення на нуль).")

        xn = (pk * xm - pm * xk) / (pk - pm)
        pn = fn.df(xn)
        fn_val = fn.f(xn)

        rows.append((k, xm, pm, xk, pk, xn, pn, fn_val))
        if abs(pn) <= eps:
            return xn, fn_val, rows, fn.df_calls, k

        xm, pm, xk, pk = xk, pk, xn, pn

    raise RuntimeError("Перевищено максимальну кількість ітерацій.")


def main():
    # Інтервал локалізації зі Свенна (ЛР 1-2) для варіанта 1: [1.75, 2.15]
    a0 = 1.75
    b0 = 2.15
    eps = 1e-3

    fn = FunctionAndFirstDerivative()

    print("=== 1. МЕТОД СІЧНИХ ===")
    x_b, f_b, rows_b, df_calls_b, iters_b = secant_method_bracketed(fn, a0=a0, b0=b0, eps=eps)
    for k, xm, pm, xk, pk, xn, pn, f_val, act in rows_b:
        print(
            f"k={k:2d} | x_prev={xm:.6f} f'={pm:+.5f} | x_curr={xk:.6f} f'={pk:+.5f} | "
            f"x_next={xn:.6f} f'={pn:+.6f} | f={f_val:.6f} | {act}"
        )
    print(
        f"Підсумок: x* = {x_b:.6f}, f(x*) = {f_b:.6f}, "
        f"ітерацій n = {iters_b}, обчислень f' = {df_calls_b} (n+2 = {iters_b + 2}), f'' = 0\n"
    )

    print("=== 2. ЕКСПЕРИМЕНТ: «ЧИСТІ» СІЧНІ (ДВІ ОСТАННІ ТОЧКИ) ===")
    x_p, f_p, rows_p, df_calls_p, iters_p = secant_method_pure(fn, a0=a0, b0=b0, eps=eps)
    for k, xm, pm, xk, pk, xn, pn, f_val in rows_p:
        print(
            f"k={k:2d} | x_prev={xm:.6f} f'={pm:+.5f} | x_curr={xk:.6f} f'={pk:+.5f} | "
            f"x_next={xn:.6f} f'={pn:+.6f} | f={f_val:.6f}"
        )
    print(
        f"Підсумок («чисті» січні): x* = {x_p:.6f}, f(x*) = {f_p:.6f}, "
        f"ітерацій n = {iters_p}, обчислень f' = {df_calls_p}, f'' = 0"
    )


if __name__ == "__main__":
    main()