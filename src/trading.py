"""Variance-risk-premium trading test for notebook 07, following the frozen rule (reports/preregistration.md,
"Trading rule").

A position is a one-month variance swap entered at a forecast origin and held to settlement 21 trading days
later. Its strike is the implied variance read from the VIX, (VIX / 100) ** 2, and it settles on the realized
variance of the next 21 daily returns. Everything here is a research proxy: no executable quotes, collateral,
financing or hedging costs are modeled.

Units: variances are decimals (a volatility of 20 is 0.04). P&L is reported in variance points, decimal
variance times 10,000, so a volatility of 20 is 400 variance points.
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252
VARIANCE_POINTS = 10_000   # decimal variance to variance points, which are vol points squared


def forward_realized_variance(ret, horizon):
    """Annualized realized variance of the next `horizon` daily returns, as a decimal, dated at the origin.

    The variance-swap convention: an uncentered sum of squared log returns, (252 / horizon) * sum(r ** 2) over
    returns t+1 ... t+horizon. It differs from the forecasting target, which is a demeaned sample standard
    deviation; the protocol states that the payoff uses this estimator. The last `horizon` origins are NaN:
    their window has not finished.
    """
    return (TRADING_DAYS / horizon) * ret.pow(2).rolling(horizon).sum().shift(-horizon)


def variance_gap(vix, forecast):
    """Implied minus forecast variance (decimals), from the VIX and a volatility forecast in vol points."""
    return (vix / 100) ** 2 - (forecast / 100) ** 2


def signal(gap, threshold):
    """Position from the registered rule: -1 short variance, +1 long variance, 0 flat.

    `gap` is implied minus forecast variance. Short when the gap exceeds `threshold` (the median gap over the
    training set); long when the gap is negative; flat in between. `threshold` must be positive, otherwise
    the two conditions would overlap, and no gap may be missing, otherwise a missing value would pass as flat.
    """
    if not threshold > 0:
        raise ValueError("the rule assumes a positive threshold: implied variance above the forecast on a typical day")
    if gap.isna().any():
        raise ValueError("a gap is missing: the VIX or the forecast has no value on an entry date")
    return pd.Series(np.where(gap > threshold, -1, np.where(gap < 0, 1, 0)), index=gap.index)


def variance_swap_pnl(position, vix, realized_var, cost=0.0):
    """P&L at settlement of unit-notional variance swaps, in variance points.

    `position` is -1, 0 or +1 at each entry date, `vix` the VIX at entry (vol points), `realized_var` the
    realized variance over the holding window (decimal) and `cost` a strike haircut in vol points, applied
    against the position: a seller receives the strike of VIX - cost, a buyer pays the strike of VIX + cost.
    Short: strike - realized. Long: realized - strike. Flat: zero.
    """
    haircut = np.where(position < 0, -cost, np.where(position > 0, cost, 0.0))   # a seller gets less, a buyer pays more
    strike = ((vix + haircut) / 100) ** 2
    pnl = np.where(position < 0, strike - realized_var, np.where(position > 0, realized_var - strike, 0.0))
    return pd.Series(VARIANCE_POINTS * pnl, index=position.index)


def strategy_stats(pnl, position, periods_per_year=12):
    """Settlement-only statistics of a series of non-overlapping positions (one per block, flat blocks included).

    Sharpe is the mean over the standard deviation of the block P&L, annualized by the square root of
    `periods_per_year` (a block of 21 trading days is about one month). The hit rate is the share of the
    positions taken (not flat) that made money. Drawdown is the largest fall of cumulative P&L below its
    earlier peak, counting the starting level of zero as a peak.
    """
    taken = position != 0
    cumulative = pnl.cumsum()
    drawdown = (cumulative - cumulative.cummax().clip(lower=0)).min()
    std = pnl.std(ddof=1)
    if std > 0:
        sharpe = np.sqrt(periods_per_year) * pnl.mean() / std
    else:
        sharpe = np.nan   # no variation: every block flat
    if taken.any():
        hit_rate = (pnl[taken] > 0).mean()
    else:
        hit_rate = np.nan
    return {
        "blocks": len(pnl), "short": int((position < 0).sum()), "long": int((position > 0).sum()), "flat": int((~taken).sum()),
        "total P&L": pnl.sum(), "mean P&L": pnl.mean(), "std": std, "Sharpe (annualized)": sharpe,
        "hit rate": hit_rate, "worst block": pnl.min(), "max drawdown": drawdown,
    }
