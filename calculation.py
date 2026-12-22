import numpy as np
import matplotlib.pyplot as plt
from decimal import Decimal, getcontext, ROUND_HALF_UP
import mpmath as mp

prec = 10
getcontext().prec = prec + 10
mp.mp.dps = prec + 10
precision_final = Decimal("1E-10")

def fmt(v):
    return v.quantize(precision_final, rounding=ROUND_HALF_UP)

def to_mpf(x) -> mp.mpf:
    return mp.mpf(str(x))
  
def xi_p(t: Decimal, p: Decimal) -> Decimal:
    """xi_p(t) = inf_{s in R} { (1-t)|s-t|^p + t|s+1-t|^p - |s|^p }, p >= 2."""
    t_mp = to_mpf(t)
    p_mp = to_mpf(p)

    if t == 0 or t == 1:
        return Decimal(0)

    def f(s):
        term1 = (1 - t_mp) * mp.power(mp.fabs(s - t_mp), p_mp)
        term2 = t_mp * mp.power(mp.fabs(s + 1 - t_mp), p_mp)
        term3 = mp.power(mp.fabs(s), p_mp)
        return term1 + term2 - term3

    a = t_mp - 1
    b = t_mp

    
    phi = (mp.sqrt(5) - 1) / 2
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = f(c)
    fd = f(d)

    tol = mp.mpf("1e-40")
    for _ in range(200):
        if abs(b - a) < tol:
            break
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - phi * (b - a)
            fc = f(c)
        else:
            a = c
            c = d
            fc = fd
            d = a + phi * (b - a)
            fd = f(d)

    s_star = (a + b) / 2
    res = f(s_star)
    return Decimal(str(res))

def E_p_func(p: Decimal) -> Decimal:
    """2 <= p < infinity."""
    p_mp = to_mpf(p)
    exponent = (mp.mpf("0.5") - mp.mpf("1") / p_mp)

    def integrand(t_mp):
        t_dec = Decimal(str(t_mp))
        xi_val = to_mpf(xi_p(t_dec, p))
        term = mp.mpf("0.5") - xi_val
        if term < 0 and abs(term) < mp.mpf("1e-30"):
            term = mp.mpf("0")
        return mp.power(term, exponent)

    integral_val = mp.quad(integrand, [0, 1])
    res = (p_mp / 2) * integral_val
    return Decimal(str(res))

def calc_for_p_gt_2(p: Decimal, b: Decimal = None):
    """Расчет параметров для 2 <= p < infinity."""
    Ep = E_p_func(p)
    sqrt2 = Decimal(2).sqrt()
    delta_p = min(sqrt2, Ep)

    result = {"E_p": Ep, "delta_p": delta_p}

    if b is not None:
        if not (Decimal(0) < b <= Decimal(1)):
            raise ValueError("b должно принадлежать (0, 1]")
        
        p_mp = to_mpf(p)
        b_mp = to_mpf(b)

        # Исправленная формула: 2^{1-p} * b^{p/2}
        term1 = to_mpf(delta_p) / 2
        term2 = mp.power(2, 1 - p_mp) * mp.power(b_mp, p_mp / 2)
        
        qp0_b = min(term1, term2)
        result["q_p^0(b)"] = Decimal(str(qp0_b))

    return result

def I_p_mpf(p_mp: mp.mpf, r_mp: mp.mpf) -> mp.mpf:
    """1 <= p <= 2, 0 <= r <= D_p"""
    if r_mp == 0:
        return mp.mpf("0")

    exponent = mp.mpf("1") / p_mp - mp.mpf("0.5")
    base_const = mp.power(2, 1 - p_mp)

    def integrand(t):
        val = base_const - t * (1 - t) * (r_mp ** 2)
        if val < 0 and abs(val) < mp.mpf("1e-40"):
            val = mp.mpf("0")
        return mp.power(val, exponent)

    integral_val = mp.quad(integrand, [0, 1])
    return (2 * r_mp / p_mp) * integral_val

def I_p(p: Decimal, r: Decimal) -> Decimal:
    return Decimal(str(I_p_mpf(to_mpf(p), to_mpf(r))))


def D_p(p: Decimal) -> Decimal:
    return Decimal(2) ** (Decimal(1) - p / Decimal(2))


def _solve_monotone(func, target, lo, hi):
    f_lo = func(lo) - target
    f_hi = func(hi) - target

    if f_lo > 0 or f_hi < 0:
        raise ValueError(f"Корень не локализован на [{lo}, {hi}]: f(lo)={f_lo}, f(hi)={f_hi}")

    if f_lo == 0:
        return lo
    if f_hi == 0:
        return hi

    a, b = lo, hi
    for _ in range(200):
        mid = (a + b) / 2
        f_mid = func(mid) - target
        if abs(f_mid) < mp.mpf("1e-30") or abs(b - a) < mp.mpf("1e-30"):
            return mid
        if f_mid < 0:
            a = mid
        else:
            b = mid

    root = mp.findroot(lambda x: func(x) - target, (a, b))
    return root


def solve_qp_b(p: Decimal, b: Decimal) -> Decimal:
    """q_p(b) in (0, D_p/2]: I_p(q_p(b)) = b/2."""
    if not (Decimal(0) < b <= Decimal(1)):
        raise ValueError("b not in (0, 1]")

    p_mp = to_mpf(p)
    Dp_mp = mp.power(2, 1 - p_mp / 2)
    target = to_mpf(b) / 2

    def func(r):
        return I_p_mpf(p_mp, r)

    hi = Dp_mp / 2

    if func(hi) < target:
        raise ValueError(
            f"For p={p}, b={b}, q_p(b) > D/2"
        )

    root = _solve_monotone(func, target, mp.mpf("0"), hi)
    return Decimal(str(root))


def solve_dp_b(p: Decimal, b: Decimal) -> Decimal:
    """d_p(b) in (0, D_p]: I_p(d_p(b)) = b."""
    if not (Decimal(0) < b <= Decimal(1)):
        raise ValueError("b not in (0, 1]")

    p_mp = to_mpf(p)
    Dp_mp = mp.power(2, 1 - p_mp / 2)
    target = to_mpf(b)

    def func(r):
        return I_p_mpf(p_mp, r)

    if func(Dp_mp) < target:
        raise ValueError(
            f"For p={p}, b={b}, d_p(b) > D_p"
        )

    root = _solve_monotone(func, target, mp.mpf("0"), Dp_mp)
    return Decimal(str(root))

def alpha(p: Decimal, b: Decimal) -> Decimal:
    """alpha(p, b)"""
    p_mp = to_mpf(p)
    b_mp = to_mpf(b)

    if p <= 2:
        qp = to_mpf(solve_qp_b(p, b))
        if qp == 0:
            raise ValueError("q_p(b) = 0")
        # 2^{2-p} / (4 q_p(b)^2)
        term = mp.power(2, 2 - p_mp) / (4 * qp**2)
        res = mp.sqrt(mp.mpf("0.5") + term)
    else:
        # delta_p = min(sqrt(2), E_p)
        Ep = to_mpf(E_p_func(p))
        delta_p = min(mp.sqrt(2), Ep)
        # q_p^0(b) = min(delta_p/2, 2^{1-p} b^{p/2})
        qp0 = min(delta_p / 2, mp.power(2, 1 - p_mp) * mp.power(b_mp, p_mp / 2))
        if qp0 == 0:
            raise ValueError("q_p^0(b) = 0")
        term = (delta_p ** 2) / (4 * qp0 ** 2)
        res = mp.sqrt(mp.mpf("0.5") + term)

    return Decimal(str(res))


def beta(p: Decimal, b: Decimal) -> Decimal:
    """beta(p, b)"""
    p_mp = to_mpf(p)
    b_mp = to_mpf(b)

    if p <= 2:
        dp = to_mpf(solve_dp_b(p, b))
        if dp == 0:
            raise ValueError("d_p(b) = 0")
        term = mp.power(2, 2 - p_mp) / (dp ** 2)
        res = mp.sqrt(mp.mpf("0.5") + term)
    else:
        Ep = to_mpf(E_p_func(p))
        delta_p = min(mp.sqrt(2), Ep)
        # 2^{p-2} * delta_p^2 * b^{-p}
        term = mp.power(2, p_mp - 2) * (delta_p ** 2) * mp.power(b_mp, -p_mp)
        res = mp.sqrt(mp.mpf("0.5") + term)

    return Decimal(str(res))

def x_func(p: Decimal, b: Decimal) -> Decimal:
    """x(p, b)"""
    p_mp = to_mpf(p)
    b_mp = to_mpf(b)

    if not (Decimal(0) < b <= Decimal(1)):
        raise ValueError("b not in (0, 1]")

    if p <= 2:
        pref = mp.power(2, 1 + 2 / p_mp) / (p_mp ** 2 * b_mp ** 2)
        inner = mp.mpf("1") - (p_mp ** 2 * b_mp ** 2) / (24 * mp.power(2, 2 / p_mp))
        if inner < 0:
            raise ValueError("Negative base of exponent")
        term = pref * mp.power(inner, (2 - p_mp) / p_mp)
    else:
        pref = (p_mp ** 2) * mp.power(2, 2*p_mp - 7 + 2 / p_mp) / mp.power(b_mp, p_mp)
        inner = mp.mpf("1") - mp.mpf("1") / (mp.power(2, p_mp) - 1)
        if inner < 0:
            raise ValueError("Negative base of exponent")
        term = pref * mp.power(inner, (p_mp - 2) / p_mp)

    res = mp.sqrt(mp.mpf("0.5") + term)
    return Decimal(str(res))


def y_func(p: Decimal, b: Decimal) -> Decimal:
    """Вычисляет y(p, b)."""
    p_mp = to_mpf(p)
    b_mp = to_mpf(b)

    if not (Decimal(0) < b <= Decimal(1)):
        raise ValueError("b not in (0, 1]")

    if p <= 2:
        # 2^{1 + 2/p} / (p^2 b^2)
        pref = mp.power(2, 1 + 2 / p_mp) / (p_mp ** 2 * b_mp ** 2)
        # 1 - p^2 b^2 / (6 * 2^{2/p})
        inner = mp.mpf("1") - (p_mp ** 2 * b_mp ** 2) / (6 * mp.power(2, 2 / p_mp))
        if inner < 0:
            raise ValueError("Negative base of exponent")
        term = pref * mp.power(inner, (2 - p_mp) / p_mp)
    else:
        # p^2 * 2^{p - 5 + 2/p} / b^p
        pref = (p_mp ** 2) * mp.power(2, p_mp - 5 + 2 / p_mp) / mp.power(b_mp, p_mp)
        # 1 - 1/(2^p - 1)
        inner = mp.mpf("1") - mp.mpf("1") / (mp.power(2, p_mp) - 1)
        if inner < 0:
            raise ValueError("Negative base of exponent for")
        term = pref * mp.power(inner, (p_mp - 2) / p_mp)

    res = mp.sqrt(mp.mpf("0.5") + term)
    return Decimal(str(res))

b = Decimal(0.5)
p = Decimal(1.8)
print(fmt(1+1/b), fmt(alpha(p,b)), fmt(x_func(p,b)), fmt(beta(p,b)), fmt(y_func(p,b)))
