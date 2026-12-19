"""多期限低延迟趋势线、周截面残差与行业市值中性化。"""

import numpy as np
import pandas as pd
from scipy.signal import lfiltic, lfilter
from .market import Market

TERMS = (3, 5, 10, 20, 30, 60, 90, 120, 180, 250)
WINDOW = 8


def trend(prices, d):
    """以相邻两个 d 日均值初始化，按有效报价日递推 LLT。"""
    a = 2 / (d + 1)
    num = [a - a * a / 4, a * a / 2, -a + 3 * a * a / 4]
    den = [1, -2 * (1 - a), (1 - a) ** 2]
    line = np.full(len(prices), np.nan)
    if len(prices) >= d:
        line[d - 1] = prices[:d].mean()
    if len(prices) > d:
        line[d] = prices[1 : d + 1].mean()
    if len(prices) > d + 1:
        state = lfiltic(num, den, [line[d], line[d - 1]], [prices[d], prices[d - 1]])
        line[d + 1 :] = lfilter(num, den, prices[d + 1 :], zi=state)[0]
    return line


def weekly_features(close, last):
    """仅存周末特征，不将停牌期间的缺失价格填成零。"""
    features = np.full((len(last), close.shape[1], len(TERMS)), np.nan)
    for j in range(close.shape[1]):
        obs = np.flatnonzero(np.isfinite(close[:, j]))
        prices = close[obs, j]
        _, w, pos = np.intersect1d(last, obs, assume_unique=True, return_indices=True)
        for k, d in enumerate(TERMS):
            features[w, j, k] = trend(prices, d)[pos] / prices[pos]
    return features


def residuals(prices, features, eligible):
    """上周末的十项特征拟合本周的收盘到收盘收益。"""
    resid = np.full(prices.shape, np.nan)
    for w in range(1, len(prices)):
        y = prices[w] / prices[w - 1] - 1
        keep = eligible[w] & np.isfinite(y) & np.isfinite(features[w - 1]).all(axis=1)
        if keep.sum() <= features.shape[2] + 1:
            continue
        x = np.column_stack([np.ones(keep.sum()), features[w - 1, keep]])
        beta, _, rank, _ = np.linalg.lstsq(x, y[keep], rcond=None)
        if rank == x.shape[1]:
            resid[w, keep] = y[keep] - x @ beta
    return resid


def neutralize(raw, size, sector):
    clipped = np.clip(raw, *np.quantile(raw, [0.01, 0.99]))
    if clipped.std() == 0:
        return np.full(len(raw), np.nan)
    z = (clipped - clipped.mean()) / clipped.std()
    dummy = sector[:, None] == np.unique(sector)[None, 1:]
    design = np.column_stack([np.ones(len(z)), np.log(size), dummy])
    beta = np.linalg.lstsq(design, z, rcond=None)[0]
    clean = z - design @ beta
    if clean.std() < 1e-12:
        return np.full(len(raw), np.nan)
    return (clean - clean.mean()) / clean.std()


def signals(market: Market, features, *, all_a):
    """沪深和全 A 独立回归。仅多因子候选池要求正 PB。"""
    valid = market.eligible.copy()
    if not all_a:
        valid[:, market.beijing] = False
    resid = residuals(market.close[market.last], features, valid)
    smooth = pd.DataFrame(resid).rolling(WINDOW, min_periods=WINDOW).mean().to_numpy()
    valid &= np.isfinite(smooth) & (market.size > 0) & (market.sector >= 0)
    if all_a:
        valid &= market.pb > 0
    factor = np.full_like(smooth, np.nan)
    for w, keep in enumerate(valid):
        if keep.sum() >= 12:
            factor[w, keep] = neutralize(
                smooth[w, keep], market.size[w, keep], market.sector[w, keep]
            )
    return factor
