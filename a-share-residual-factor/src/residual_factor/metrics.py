"""周度因子检验、复合年化绩效与配对超额收益。"""

from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from .portfolio import GROUPS


def performance(returns):
    r = np.asarray(returns, float)
    nav = np.r_[1.0, np.cumprod(1 + r)]
    sd = r.std(ddof=1)
    return dict(
        annual_return=nav[-1] ** (52 / len(r)) - 1,
        volatility=sd * np.sqrt(52),
        sharpe=r.mean() / sd * np.sqrt(52) if sd else np.nan,
        max_drawdown=(nav / np.maximum.accumulate(nav) - 1).min(),
        final_nav=nav[-1],
    )


def inference(values):
    """对逐周统计量的均值做 HAC 推断。收益差与预测斜率使用基点。"""
    y = np.asarray(values, float)
    fit = OLS(y, np.ones((len(y), 1))).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": 8, "kernel": "bartlett", "use_correction": True},
        use_t=False,
    )
    lo, hi = fit.conf_int()[0]
    return dict(
        mean=y.mean(),
        sd=y.std(ddof=1),
        negative_share=(y < 0).mean(),
        positive_share=(y > 0).mean(),
        se=fit.bse[0],
        t=fit.tvalues[0],
        ci_low=lo,
        ci_high=hi,
    )


def validate(data):
    if len(data) != 727 or not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("样本应为 727 个完整持有周")
    dates = data[["signal_date", "buy_date", "end_date"]].astype(str)
    if not ((dates.signal_date < dates.buy_date) & (dates.buy_date <= dates.end_date)).all():
        raise ValueError("信号与持有时点错位")
    if not dates.signal_date.is_monotonic_increasing or not dates.signal_date.is_unique:
        raise ValueError("信号日须严格递增")
    if not np.array_equal(dates.signal_date.values[1:], dates.end_date.values[:-1]):
        raise ValueError("交易周不连续")
    if dates.buy_date.iloc[0] != "20100104" or dates.end_date.iloc[-1] != "20240329":
        raise ValueError("持有期与历史研究区间不一致")
    if (
        not data.selected.eq((data.all_count + 4) // 5).all()
        or (data.pairs > data.shsz_count).any()
    ):
        raise ValueError("选股比例或配对数量异常")


def evaluate(data: pd.DataFrame, out: Path):
    validate(data)
    out.mkdir(parents=True, exist_ok=True)
    returns = data[
        [*GROUPS, "benchmark", "gross_base", "gross_extended", "net_base", "net_extended"]
    ].copy()
    returns["long_short"] = data.g1 - data.g5
    stats = pd.DataFrame({k: performance(r) for k, r in returns.items()}).T
    stats.to_csv(out / "performance.csv", index_label="portfolio")
    years = data.end_date.astype(str).str[:4]
    ((1 + returns).groupby(years).prod() - 1).to_csv(out / "annual.csv", index_label="year")
    nav = (1 + returns).cumprod()
    nav.index = data.end_date
    nav.to_csv(out / "nav.csv")
    tests = {"rank_ic": inference(data.rank_ic), "slope_bp": inference(data.slope_bp)}
    differences = {}
    for scenario in ("gross", "net"):
        strategy = scenario + "_extended"
        for reference in (scenario + "_base", "benchmark"):
            key = strategy + "_minus_" + reference
            diff = returns[strategy] - returns[reference]
            tests[key + "_bp"] = inference(diff * 10000)
            differences[key] = {
                "annual_diff_pp": 100
                * (
                    stats.loc[strategy, "annual_return"] - stats.loc[reference, "annual_return"]
                ),
                "weekly_mean_bp": diff.mean() * 10000,
                "win_rate": (diff > 0).mean(),
            }
    pd.DataFrame(tests).T.to_csv(out / "inference.csv", index_label="series")
    pd.DataFrame(differences).T.to_csv(out / "excess.csv", index_label="comparison")
    data[["shsz_count", "all_count", "selected"]].quantile([0, 0.25, 0.5, 0.75, 1]).to_csv(
        out / "sample_sizes.csv", index_label="quantile"
    )
    return stats
