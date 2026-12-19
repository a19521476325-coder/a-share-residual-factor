"""五分组、规模价值模型和加入低残差的扩展模型。"""

import numpy as np
from scipy.stats import rankdata, spearmanr
from .market import Market
from .factors import signals, weekly_features
import pandas as pd

GROUPS = ("g1", "g2", "g3", "g4", "g5")
MODELS = ("base", "extended")
FEE = 0.0005


def select(factor, size, pb):
    """输入按股票代码升序排列，分数相同时保持这一顺序。"""
    ids = np.flatnonzero(np.isfinite(factor))
    if len(ids) == 0:
        raise ValueError("多因子股票池为空")
    n = (len(ids) + 4) // 5
    ranks = [
        rankdata(x, method="average") / len(ids)
        for x in (-np.log(size[ids]), 1 / pb[ids], -factor[ids])
    ]
    base = (ranks[0] + ranks[1]) / 2
    extended = (ranks[0] + ranks[1] + ranks[2]) / 3
    return [ids[np.argsort(-s, kind="stable")[:n]] for s in (base, extended)]


def prediction(factor, returns):
    """在同一批观测上估计秩相关、含截距一元回归斜率及决定系数。"""
    valid = np.isfinite(factor) & np.isfinite(returns)
    x, y = factor[valid], returns[valid]
    if len(x) < 3 or not x.std() or not y.std():
        raise ValueError("截面样本不足或无变异")
    slope = np.cov(x, y)[0, 1] / x.var(ddof=1)
    return dict(
        pairs=len(x),
        rank_ic=spearmanr(x, y).statistic,
        slope_bp=slope * 1e4,
        r_squared=np.corrcoef(x, y)[0, 1] ** 2,
    )


class Accounts:
    """各组合分账。旧仓解冻的现金到下次调仓才可使用。"""

    def __init__(self, n_stocks, fees):
        self.fees = np.asarray(fees, float)
        self.cash = np.ones(len(fees))
        self.value = self.cash.copy()
        self.locked = np.zeros((len(fees), n_stocks))
        self.mark = np.zeros(n_stocks)

    def trade(self, m, a, b, baskets):
        """按可用现金等权买入。未成交的配额留现，停牌仓位顺延。"""
        new = np.zeros_like(self.locked)
        bought = np.zeros(len(baskets))
        for j, ids in enumerate(baskets):
            budget = self.cash[j] / (len(ids) * (1 + self.fees[j]))
            prices = m.buy[a, ids]
            fill = np.isfinite(prices) & (prices > 0)
            new[j, ids[fill]] = budget / prices[fill]
            bought[j] = fill.sum() * budget
        self.cash -= bought * (1 + self.fees)
        sold = np.zeros_like(bought)
        for day in range(a, b + 1):
            quoted = np.isfinite(m.close[day])
            self.mark[quoted] = m.close[day, quoted]
            # 先前延卖仓位可在周中卖出，本周新仓到周末才允许卖出。
            if day == b:
                self.locked += new
            active = np.flatnonzero(self.locked.any(axis=0))
            price = m.sell[day, active]
            exit_ids = active[np.isfinite(price)]
            sold += (self.locked[:, exit_ids] * m.sell[day, exit_ids]).sum(axis=1)
            self.locked[:, exit_ids] = 0
            # 退市且无清算价时核销未卖出的份额。
            self.locked[:, active[m.delist[active] <= m.days[day]]] = 0
        self.cash += sold * (1 - self.fees)
        value = self.cash + (self.locked * self.mark).sum(axis=1)
        if (self.cash < -1e-9).any() or (value <= 0).any():
            raise ValueError("组合现金或净值异常")
        ret = value / self.value - 1
        turnover = (sold + bought) / self.value
        self.value = value
        return ret, turnover


def backtest(m: Market, shsz, all_a):
    """信号滞后一周成交；多因子毛收益、净收益使用同一批目标股票。"""
    accounts = Accounts(len(m.codes), [0.0] * 7 + [FEE, FEE])
    rows = []
    for w in range(1, len(m.last)):
        a, b = m.first[w], m.last[w]
        if not "20100101" <= m.days[a] <= "20240329":
            continue
        factor = shsz[w - 1]
        ids = np.flatnonzero(np.isfinite(factor))
        if len(ids) < 5:
            raise ValueError(f"{m.days[a]} 无法分为五组")
        groups = np.array_split(ids[np.argsort(factor[ids], kind="stable")], 5)
        picks = select(all_a[w - 1], m.size[w - 1], m.pb[w - 1])
        ret, turnover = accounts.trade(m, a, b, groups + picks + picks)
        label = m.sell[b, ids] / m.buy[a, ids] - 1
        rec = dict(
            signal_date=m.days[m.last[w - 1]],
            buy_date=m.days[a],
            end_date=m.days[b],
            shsz_count=len(ids),
            all_count=np.isfinite(all_a[w - 1]).sum(),
            selected=len(picks[0]),
            benchmark=m.benchmark[w] / m.benchmark[w - 1] - 1,
            **prediction(factor[ids], label),
        )
        rec.update(zip(GROUPS, ret[:5]))
        for offset, scenario in [(5, "gross"), (7, "net")]:
            for i, model in enumerate(MODELS):
                name = f"{scenario}_{model}"
                rec[name] = ret[offset + i]
                rec[name + "_turnover"] = turnover[offset + i]
        rows.append(rec)
    return pd.DataFrame(rows)


def simulate(market):
    features = weekly_features(market.close, market.last)
    shsz = signals(market, features, all_a=False)
    all_a = signals(market, features, all_a=True)
    return backtest(market, shsz, all_a)
