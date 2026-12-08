import math


class FunctionAndDerivatives:
   
    def __init__(self):
        self.f_calls = 0
        self.df_calls = 0
        self.d2f_calls = 0

    def reset(self):
        self.f_calls = 0
        self.df_calls = 0
        self.d2f_calls = 0

    def _check_x(self, x: float):
        if x <= 0:
            raise ValueError("Аргумент x должен быть > 0 для ln(x).")

    def f(self, x: float) -> float:
        self._check_x(x)
        self.f_calls += 1
        return (4.0 * x + 0.5 * (x ** 2)) * math.log(x) - 0.25 * (x ** 2) - 8.0 * x

    def df(self, x: float) -> float:
        self._check_x(x)
        self.df_calls += 1
        return (4.0 + x) * math.log(x) - 4.0

    def d2f(self, x: float) -> float:
        self._check_x(x)
        self.d2f_calls += 1
        return math.log(x) + 4.0 / x + 1.0


def newton_classical(fn: FunctionAndDerivatives, x0: float, eps: float = 1e-6, max_iter: int = 50):
    
    fn.reset()
    xk = x0
    rows = []

    for k in range(max_iter):
        df_val = fn.df(xk)
        d2f_val = fn.d2f(xk)
        f_val = fn.f(xk)

        if abs(df_val) <= eps:
            rows.append((k, xk, f_val, df_val, d2f_val, None, "СТОП (|f'| <= eps)"))
            return xk, f_val, rows, k

        if abs(d2f_val) <= 1e-15:
            raise RuntimeError(f"Вторая производная близка к 0 в точке x={xk:.6f}.")

        step = -df_val / d2f_val
        x_next = xk + step
        rows.append((k, xk, f_val, df_val, d2f_val, x_next, f"dx={step:+.6f}"))
        xk = x_next

    f_final = fn.f(xk)
    return xk, f_final, rows, max_iter


def newton_raphson_damped(
    fn: FunctionAndDerivatives,
    x0: float,
    eps: float = 1e-6,
    alpha: float = 0.2,
    t_min: float = 1e-4,
    max_iter: int = 50,
):
   
    fn.reset()
    xk = x0
    fk = fn.f(xk)
    dfk = fn.df(xk)
    d2fk = fn.d2f(xk)

    rows = []
    k = 0

    while k < max_iter:
        if abs(dfk) <= eps:
            return xk, fk, rows, k, "критерий |f'(x_k)| <= eps"

        if abs(d2fk) <= 1e-15:
            return xk, fk, rows, k, "остановка: f''(x_k) ~ 0"

        t = 1.0
        accepted = False

        while t >= t_min:
            x_bar = xk - t * (dfk / d2fk)
            if x_bar <= 0:
                t *= 0.5
                continue

            df_bar = fn.df(x_bar)
            if abs(df_bar) <= eps:
                f_bar = fn.f(x_bar)
                rows.append((k, t, xk, fk, dfk, d2fk, x_bar, f_bar, df_bar, "СТОП (|f'(x~)| <= eps)"))
                return x_bar, f_bar, rows, k + 1, "критерий |f'(x~)| <= eps"

            f_bar = fn.f(x_bar)
            rhs = -alpha * t * (dfk ** 2) / d2fk
            cond_ok = (f_bar - fk) <= rhs

            if cond_ok:
                rows.append(
                    (k, t, xk, fk, dfk, d2fk, x_bar, f_bar, df_bar, f"принят (k->{k + 1})")
                )
                xk = x_bar
                fk = f_bar
                dfk = df_bar
                d2fk = fn.d2f(xk)
                k += 1
                accepted = True
                break
            else:
                rows.append(
                    (k, t, xk, fk, dfk, d2fk, x_bar, f_bar, df_bar, f"дроблен. t/2 (df={f_bar - fk:+.5f})")
                )
                t *= 0.5

        if not accepted:
            return xk, fk, rows, k, f"остановка: t < t_min ({t_min})"

    return xk, fk, rows, k, "достигнут лимит итераций"


def main():
    # Начальная точка x0 = 1.95 (вариант 1)
    x0 = 1.95
    eps = 1e-6
    alpha = 0.2
    t_min = 1e-4

    fn = FunctionAndDerivatives()

    print("=== 1. КЛАССИЧЕСКИЙ МЕТОД НЬЮТОНА ===")
    x_n, f_n, n_rows, n_iters = newton_classical(fn, x0=x0, eps=eps)
    for k, xk, fk, dfk, d2fk, x_nxt, note in n_rows:
        nxt_str = f"{x_nxt:.6f}" if x_nxt is not None else "   ---   "
        print(
            f"k={k:2d} | x={xk:.6f} | f={fk:.6f} | f'={dfk:+.3e} | f''={d2fk:.5f} | "
            f"x_next={nxt_str} | {note}"
        )
    print(
        f"Итог Ньютона: x* = {x_n:.6f}, f(x*) = {f_n:.6f}, итераций = {n_iters}, "
        f"вызовов f={fn.f_calls}, f'={fn.df_calls}, f''={fn.d2f_calls}\n"
    )

    print("=== 2. МЕТОД НЬЮТОНА-РАФСОНА С РЕГУЛИРОВАНИЕМ ШАГА ===")
    x_nr, f_nr, nr_rows, nr_iters, stop_reason = newton_raphson_damped(
        fn, x0=x0, eps=eps, alpha=alpha, t_min=t_min
    )
    for k, t_val, xk, fk, dfk, d2fk, xb, fb, dfb, note in nr_rows:
        print(
            f"k={k:2d} t={t_val:.3f} | x={xk:.5f} f'={dfk:+.2e} | x~={xb:.5f} f~={fb:.5f} | {note}"
        )
    print(
        f"Итог Ньютона-Рафсона: x* = {x_nr:.6f}, f(x*) = {f_nr:.6f}, итераций = {nr_iters} "
        f"({stop_reason}), вызовов f={fn.f_calls}, f'={fn.df_calls}, f''={fn.d2f_calls}\n"
    )

    print("=== СРАВНЕНИЕ МЕТОДОВ ===")
    print(f"Ньютон:        x*={x_n:.6f}, f(x*)={f_n:.6f}, итераций={n_iters}")
    print(f"Ньютон-Рафсон: x*={x_nr:.6f}, f(x*)={f_nr:.6f}, итераций={nr_iters}")


if __name__ == "__main__":
    main()