from __future__ import annotations
import math

def american_to_decimal(odds: int) -> float:
    return (100.0 / abs(odds)) + 1.0 if odds < 0 else (odds / 100.0) + 1.0

def american_to_implied_prob(odds: int) -> float:
    return 1.0 / american_to_decimal(odds)

def devig_two_way(odds_a: int, odds_b: int) -> tuple[float, float]:
    """Proportional no-vig probabilities for a two-way market."""
    pa = american_to_implied_prob(odds_a)
    pb = american_to_implied_prob(odds_b)
    s = pa + pb
    return pa / s, pb / s

def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3e-12
    fpmin = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h

def _reg_inc_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b

def student_t_cdf(x: float, df: float = 7.0, scale: float = 10.5) -> float:
    """Exact Student-t CDF for margin/total error `x` with `df` degrees of freedom."""
    if scale <= 0:
        raise ValueError("scale must be positive")
    t = x / scale
    if t == 0.0:
        return 0.5
    prob_two_tail = _reg_inc_beta(df / (df + t * t), df / 2.0, 0.5)
    if t > 0:
        return 1.0 - 0.5 * prob_two_tail
    return 0.5 * prob_two_tail

def signed_edge_pts(
    market: str,
    model_line: float,
    market_line: float,
    side: str | None = None,
) -> float:
    """
    Positive means model favors the bet side more than the market:
    - totals: (model_total - market_total) for Over, inverted for Under
    - spreads (underdog-positive / home-spread convention): market_line - model_line
    """
    if market == "totals":
        diff = model_line - market_line
        return -diff if (side or "").strip().lower() == "under" else diff
    return market_line - model_line

def cover_prob_from_edge(
    signed_edge: float,
    market: str,
    df: float = 7.0,
    sigma_spread: float = 10.5,
    sigma_total: float = 11.8,
) -> float:
    scale = sigma_spread if market == "spreads" else sigma_total
    return min(max(student_t_cdf(signed_edge, df=df, scale=scale), 0.01), 0.99)

def expected_value_pct(p_model: float, price: int) -> float:
    return (p_model * american_to_decimal(price)) - 1.0

def fractional_kelly(
    p_model: float,
    price: int,
    fraction: float = 0.25,
    cap: float = 0.02,
) -> float:
    dec = american_to_decimal(price)
    b = dec - 1.0
    if b <= 0:
        return 0.0
    edge = (b * p_model - (1.0 - p_model)) / b
    if edge <= 0:
        return 0.0
    return min(edge * fraction, cap)

def clv_pct(
    taken_price: int,
    close_price: int,
    close_opp_price: int | None = None,
) -> float:
    taken_dec = american_to_decimal(taken_price)
    if close_opp_price is not None:
        p_fair, _ = devig_two_way(close_price, close_opp_price)
        fair_dec = 1.0 / p_fair
        return (taken_dec / fair_dec) - 1.0
    return (taken_dec / american_to_decimal(close_price)) - 1.0
