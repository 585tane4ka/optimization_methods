from fractions import Fraction


def fmt_fr(val: Fraction) -> str:
    """Форматирование точной дроби для таблиц отчёта."""
    if val.denominator == 1:
        return str(val.numerator)
    return f"{val.numerator}/{val.denominator}"


def print_simplex_table(table, basis, var_names, title: str):
    """Печать симплекс-таблицы в точных дробях."""
    m = len(table) - 1
    num_cols = len(table[0]) - 1
    print(f"--- {title} ---")
    header = f"{'базис':<7} | " + " ".join(f"{name:>6}" for name in var_names[:num_cols]) + f" | {'b':>6}"
    print(header)
    print("-" * len(header))
    for i in range(m):
        b_name = var_names[basis[i]]
        row_vals = " ".join(f"{fmt_fr(table[i][j]):>6}" for j in range(num_cols))
        print(f"{b_name:<7} | {row_vals} | {fmt_fr(table[i][-1]):>6}")
    print("-" * len(header))
    z_vals = " ".join(f"{fmt_fr(table[-1][j]):>6}" for j in range(num_cols))
    print(f"{'Z':<7} | {z_vals} | {fmt_fr(table[-1][-1]):>6}\n")


def pivot_gauss_jordan(table, basis, r: int, col: int):
    """Перерахунок Гаусса-Жордана навколо ведучого елемента (r, col) у точних дробах."""
    m = len(table) - 1
    piv = table[r][col]
    new_table = [row[:] for row in table]
    new_table[r] = [v / piv for v in table[r]]

    for i in range(m + 1):
        if i != r and table[i][col] != 0:
            factor = table[i][col]
            new_table[i] = [new_table[i][j] - factor * new_table[r][j] for j in range(len(table[0]))]

    new_basis = basis[:]
    new_basis[r] = col
    return new_table, new_basis


def extract_x_from_table(table, basis, n_vars: int):
    """Отримання значень основних змінних x_1..x_n з поточної таблиці."""
    x_vals = [Fraction(0)] * n_vars
    for row_idx, var_idx in enumerate(basis):
        if var_idx < n_vars:
            x_vals[var_idx] = table[row_idx][-1]
    return x_vals


def simplex_max(c_list, A_rows, b_list, var_names, rule: str = "dantzig", verbose: bool = True):
    """
    Табличний симплекс-метод для Z = c^T x -> max, A x <= b, b >= 0, x >= 0.
    Підтримує правила 'dantzig' та 'bland'.
    """
    m = len(A_rows)
    n = len(c_list)
    c = [Fraction(v) for v in c_list]
    A = [[Fraction(v) for v in row] for row in A_rows]
    b = [Fraction(v) for v in b_list]

    table = []
    for i in range(m):
        slack = [Fraction(1 if i == j else 0) for j in range(m)]
        table.append(A[i] + slack + [b[i]])
    table.append([-v for v in c] + [Fraction(0)] * m + [Fraction(0)])

    basis = [n + i for i in range(m)]
    protocol = []
    step_k = 0

    while True:
        x_cur = extract_x_from_table(table, basis, n)
        z_cur = table[-1][-1]
        if verbose:
            x_str = "; ".join(fmt_fr(v) for v in x_cur)
            print_simplex_table(
                table, basis, var_names,
                f"Таблиця {step_k} | вершина ({x_str}), Z = {fmt_fr(z_cur)}"
            )

        neg_cols = [j for j in range(n + m) if table[-1][j] < 0]
        if not neg_cols:
            # Оптимум знайдено
            s_vals = [
                table[basis.index(n + j)][-1] if (n + j) in basis else Fraction(0)
                for j in range(m)
            ]
            shadow_prices = [table[-1][n + j] for j in range(m)]
            return {
                "x_star": x_cur,
                "s_star": s_vals,
                "z_star": z_cur,
                "shadow_prices": shadow_prices,
                "final_table": table,
                "final_basis": basis,
                "protocol": protocol,
                "tables_count": step_k + 1,
            }

        if rule == "dantzig":
            col = min(neg_cols, key=lambda j: table[-1][j])
        elif rule == "bland":
            col = min(neg_cols)
        else:
            raise ValueError(f"Невідоме правило: {rule}")

        ratios = [
            (table[i][-1] / table[i][col], i)
            for i in range(m)
            if table[i][col] > 0
        ]
        if not ratios:
            raise ValueError("Цільова функція необмежена зверху.")

        min_ratio, row = min(ratios, key=lambda item: (item[0], basis[item[1]] if rule == "bland" else item[1]))
        entering_name = var_names[col]
        leaving_name = var_names[basis[row]]
        piv_elem = table[row][col]

        x_str = "; ".join(fmt_fr(v) for v in x_cur)
        protocol.append(
            f"k={step_k}: вершина ({x_str}), Z={fmt_fr(z_cur)}, вводимо {entering_name}, "
            f"виводимо {leaving_name}, ведучий елемент={fmt_fr(piv_elem)} (min відношення={fmt_fr(min_ratio)})"
        )

        table, basis = pivot_gauss_jordan(table, basis, row, col)
        step_k += 1


def two_phase_min(w_coeffs, ge_row, le_rows_and_rhs):
    """
    Двофазний симплекс-метод для W = w^T x -> min при:
      ge_row: (coeffs_list, rhs_val) для >=
      le_rows_and_rhs: список пар (coeffs_list, rhs_val) для <=
    У варіанті 1: x1 + 2*x2 >= 9, x1 <= 7, x2 <= 3, W = 4*x1 + 9*x2 -> min.
    """
    n = len(w_coeffs)
    m_le = len(le_rows_and_rhs)
    # Змінні: x1, x2 (0..1), s1 надлишок (2), s2, s3 додаткові (3..4), a1 штучна (5)
    var_names = ["x1", "x2", "s1", "s2", "s3", "a1"]
    total_vars = 6
    m = 1 + m_le

    # Рівняння 0: x1 + 2*x2 - s1 + a1 = 9
    row0 = [Fraction(v) for v in ge_row[0]] + [Fraction(-1), Fraction(0), Fraction(0), Fraction(1), Fraction(ge_row[1])]
    rows = [row0]

    # Рівняння 1..m_le: x_i + s_{i+1} = b_i
    for idx, (coeffs, rhs) in enumerate(le_rows_and_rhs):
        s_part = [Fraction(1 if j == idx else 0) for j in range(m_le)]
        r_vec = [Fraction(v) for v in coeffs] + [Fraction(0)] + s_part + [Fraction(0), Fraction(rhs)]
        rows.append(r_vec)

    basis = [5, 3, 4]  # a1, s2, s3

    # --- ФАЗА 1: мінімізуємо W_1 = a1 => максимізуємо (-W_1) = -a1 ---
    # Оскільки a1 = row0 - (x1 + 2*x2 - s1), то (-a1) = -9 + x1 + 2*x2 - s1
    # У рядку цілі для максимізації записуємо з протилежним знаком: (-1, -2, +1, 0, 0, 0 | -9)
    z1_row = [
        -rows[0][0],
        -rows[0][1],
        -rows[0][2],
        Fraction(0),
        Fraction(0),
        Fraction(0),
        -rows[0][-1],
    ]
    t1 = rows + [z1_row]
    step1 = 0

    print("=== ЧАСТИНА 2: ДВОФАЗНИЙ СИМПЛЕКС-МЕТОД (W -> min, ВАРІАНТ 1) ===")
    print(">>> ФАЗА 1 (мінімізація штучної змінної a1) <<<\n")
    while True:
        print_simplex_table(t1, basis, var_names, f"Фаза 1, таблиця {step1} (мінус-сума штучних = {fmt_fr(t1[-1][-1])})")
        neg = [j for j in range(total_vars) if t1[-1][j] < 0]
        if not neg:
            break
        col = min(neg, key=lambda j: t1[-1][j])
        ratios = [(t1[i][-1] / t1[i][col], i) for i in range(m) if t1[i][col] > 0]
        _, row = min(ratios, key=lambda item: item[0])
        t1, basis = pivot_gauss_jordan(t1, basis, row, col)
        step1 += 1

    print(f"Фазу 1 завершено за {step1} переходів; значення штучної змінної a1 = {fmt_fr(-t1[-1][-1])}\n")

    # --- ФАЗА 2: прибираємо стовпець a1 та підставляємо справжню ціль (-W) = -(4*x1 + 9*x2) ---
    # Поточні рівняння обмежень у базисі (без стовпця a1, індекс 5)
    base_rows_no_a1 = [r[:5] + [r[6]] for r in t1[:m]]

    # Виразимо (-W) = -4*x1 - 9*x2 через небазисні змінні:
    # Маємо: -W - 4*x1 - 9*x2 = 0 => у рядку таблиці максимізації (-W) коефіцієнти при змінних = (-w_j),
    # але якщо базисна змінна x_j уже має одиницю у своєму рядку, обнуляємо її коефіцієнт у рядку Z.
    w_vec = [Fraction(v) for v in w_coeffs] + [Fraction(0), Fraction(0), Fraction(0)]
    z2_row = [-v for v in w_vec] + [Fraction(0)]

    for r_idx, b_var in enumerate(basis):
        coeff_in_z = z2_row[b_var]
        if coeff_in_z != 0:
            z2_row = [z2_row[j] - coeff_in_z * base_rows_no_a1[r_idx][j] for j in range(6)]

    t2 = base_rows_no_a1 + [z2_row]
    var_names_p2 = ["x1", "x2", "s1", "s2", "s3"]
    step2 = 0

    print(">>> ФАЗА 2 (оптимізація справжньої цільової функції W = 4*x1 + 9*x2 -> min) <<<\n")
    while True:
        print_simplex_table(t2, basis, var_names_p2, f"Фаза 2, таблиця {step2} (-W = {fmt_fr(t2[-1][-1])})")
        neg = [j for j in range(5) if t2[-1][j] < 0]
        if not neg:
            break
        col = min(neg, key=lambda j: t2[-1][j])
        ratios = [(t2[i][-1] / t2[i][col], i) for i in range(m) if t2[i][col] > 0]
        _, row = min(ratios, key=lambda item: item[0])
        t2, basis = pivot_gauss_jordan(t2, basis, row, col)
        step2 += 1

    x_opt = extract_x_from_table(t2, basis, n)
    w_opt = -t2[-1][-1]  # бо максимізували -W
    return x_opt, w_opt, step1, step2


def main():
    # --- ЧАСТИНА 1: Z = 4*x1 + 3*x2 -> max ---
    # x1 <= 6, x2 <= 2, 2*x1 + 3*x2 <= 15, x1, x2 >= 0
    c1 = [4, 3]
    A1 = [
        [1, 0],
        [0, 1],
        [2, 3],
    ]
    b1 = [6, 2, 15]
    names1 = ["x1", "x2", "s1", "s2", "s3"]

    print("=================================================================")
    print("ЧАСТИНА 1: Z = 4*x1 + 3*x2 -> max (ПРАВИЛО ДАНЦИГА, ВАРІАНТ 1)")
    print("=================================================================\n")
    res_d = simplex_max(c1, A1, b1, names1, rule="dantzig", verbose=True)

    print("=== ПРОТОКОЛ ПЕРЕХОДІВ (ДАНЦИГ) ===")
    for line in res_d["protocol"]:
        print(" ", line)

    x_star = res_d["x_star"]
    z_star = res_d["z_star"]
    s_star = res_d["s_star"]
    y_prices = res_d["shadow_prices"]

    print(
        f"\nВідповідь Частини 1: x* = ({fmt_fr(x_star[0])}; {fmt_fr(x_star[1])}), "
        f"Z* = {fmt_fr(z_star)}, додаткові змінні s = ({fmt_fr(s_star[0])}; {fmt_fr(s_star[1])}; {fmt_fr(s_star[2])})"
    )

    # Перевірка обмежень та вершин
    print("\n=== ПЕРЕВІРКА КУТОВИХ ТОЧОК ТА ОБМЕЖЕНЬ ===")
    candidate_vertices = [
        (Fraction(0), Fraction(0)),
        (Fraction(6), Fraction(0)),
        (Fraction(6), Fraction(1)),
        (Fraction(9, 2), Fraction(2)),
        (Fraction(0), Fraction(2)),
    ]
    for vx, vy in candidate_vertices:
        ok1 = vx <= 6
        ok2 = vy <= 2
        ok3 = 2 * vx + 3 * vy <= 15
        z_val = 4 * vx + 3 * vy
        feas = "допустима" if (ok1 and ok2 and ok3) else "поза Omega"
        print(f"  ({fmt_fr(vx):>4}; {fmt_fr(vy):>4}) -> Z = {fmt_fr(z_val):>4} | {feas}")

    # Тіньові ціни та перевірка умови Куна-Таккера: grad Z = sum(y_j * a_j) по активних обмеженнях
    print("\n=== ТІНЬОВІ ЦІНИ ТА ДВОЇСТА ЗАДАЧА ===")
    print(f"Тіньові ціни з кінцевого рядка Z (під s1, s2, s3): y = ({fmt_fr(y_prices[0])}; {fmt_fr(y_prices[1])}; {fmt_fr(y_prices[2])})")
    # Активні обмеження в (6; 1): обмеження 1 (a1=(1,0), s1=0) та обмеження 3 (a3=(2,3), s3=0)
    kkt_lhs = [Fraction(4), Fraction(3)]
    kkt_rhs = [
        y_prices[0] * 1 + y_prices[1] * 0 + y_prices[2] * 2,
        y_prices[0] * 0 + y_prices[1] * 1 + y_prices[2] * 3,
    ]
    print(f"Перевірка ККТ grad Z = sum(y_j * a_j): ({fmt_fr(kkt_lhs[0])}; {fmt_fr(kkt_lhs[1])}) == ({fmt_fr(kkt_rhs[0])}; {fmt_fr(kkt_rhs[1])})")

    # Двоїста задача: W_dual = 6*y1 + 2*y2 + 15*y3 -> min при y1 + 2*y3 >= 4, y2 + 3*y3 >= 3, y >= 0
    w_dual = 6 * y_prices[0] + 2 * y_prices[1] + 15 * y_prices[2]
    print(f"Двоїста цільова функція: W_dual = 6*y1 + 2*y2 + 15*y3 = {fmt_fr(w_dual)} == Z* ({fmt_fr(z_star)})\n")

    # Прогін за правилом Бленда для порівняння шляху
    res_b = simplex_max(c1, A1, b1, names1, rule="bland", verbose=False)
    print("=== ПОРІВНЯННЯ ПРАВИЛ ДАНЦИГА ТА БЛЕНДА ===")
    print(f"Данциг: таблиць = {res_d['tables_count']}, переходів = {len(res_d['protocol'])}, x* = ({fmt_fr(x_star[0])}; {fmt_fr(x_star[1])}), Z* = {fmt_fr(z_star)}")
    print(f"Бленд:  таблиць = {res_b['tables_count']}, переходів = {len(res_b['protocol'])}, x* = ({fmt_fr(res_b['x_star'][0])}; {fmt_fr(res_b['x_star'][1])}), Z* = {fmt_fr(res_b['z_star'])}\n")

    # --- ЧАСТИНА 2: W = 4*x1 + 9*x2 -> min при x1 + 2*x2 >= 9, x1 <= 7, x2 <= 3 ---
    x_min_2, w_min_2, p1_steps, p2_steps = two_phase_min(
        w_coeffs=[4, 9],
        ge_row=([1, 2], 9),
        le_rows_and_rhs=[([1, 0], 7), ([0, 1], 3)],
    )
    print("=== ПІДСУМОК ЧАСТИНИ 2 (ДВОФАЗНИЙ МЕТОД) ===")
    print(f"Оптимум: x* = ({fmt_fr(x_min_2[0])}; {fmt_fr(x_min_2[1])}), W* = {fmt_fr(w_min_2)} (переходів: фаза 1 — {p1_steps}, фаза 2 — {p2_steps})")

    # Перевірка перебором кутових точок області частини 2 (x1 + 2*x2 >= 9, 0 <= x1 <= 7, 0 <= x2 <= 3)
    print("Перевірка кутових точок області Частини 2:")
    for vx, vy in [(Fraction(3), Fraction(3)), (Fraction(7), Fraction(1)), (Fraction(7), Fraction(3))]:
        w_val = 4 * vx + 9 * vy
        print(f"  ({fmt_fr(vx)}; {fmt_fr(vy)}): x1+2x2={fmt_fr(vx + 2*vy)} >= 9, W = {fmt_fr(w_val)}")


if __name__ == "__main__":
    main()