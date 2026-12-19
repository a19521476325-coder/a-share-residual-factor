"""历史时点匹配、复权、停牌与周度可交易样本。"""

from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np
import pandas as pd


@dataclass
class Market:
    days: pd.Index
    codes: pd.Index
    first: np.ndarray
    last: np.ndarray
    close: np.ndarray
    buy: np.ndarray
    sell: np.ndarray
    size: np.ndarray
    pb: np.ndarray
    sector: np.ndarray
    eligible: np.ndarray
    beijing: np.ndarray
    delist: np.ndarray
    benchmark: np.ndarray


def read_csv(folder, name):
    return pd.read_csv(folder / f"{name}.csv", dtype=str, keep_default_na=False)


def read_year(folder, name, year, cols):
    frame = pd.read_parquet(
        folder / name / f"{year}.parquet", columns=["trade_date", "ts_code", *cols]
    )
    if frame.duplicated(["trade_date", "ts_code"]).any():
        raise ValueError(f"{name} {year} 存在重复的股票与日期组合")
    return frame


def read_prices(folder, days, codes, weeks):
    close = np.full((len(days), len(codes)), np.nan)
    opening = close.copy()
    size = np.full((len(weeks), len(codes)), np.nan)
    pb = size.copy()
    for year in range(2007, 2025):
        daily = read_year(folder, "个股日线", year, ["open", "close"])
        adj = read_year(folder, "每日复权因子", year, ["adj_factor"])
        basic = read_year(folder, "每周市值与市净率", year, ["total_mv", "pb"])
        for frame, calendar in [(daily, days), (adj, days), (basic, weeks)]:
            if set(frame.trade_date) != set(calendar[calendar.str.startswith(str(year))]):
                raise ValueError(f"{year} 行情或估值交易日期与日历不一致")
        prices = daily.merge(adj, on=["trade_date", "ts_code"], how="left", validate="1:1")
        idx = (days.get_indexer(prices.trade_date), codes.get_indexer(prices.ts_code))
        if (idx[1] < 0).any():
            raise ValueError("行情包含未登记的股票代码")
        close[idx] = prices.close * prices.adj_factor
        opening[idx] = prices.open * prices.adj_factor
        basic = basic[basic.ts_code.isin(codes)]
        wi = (weeks.get_indexer(basic.trade_date), codes.get_indexer(basic.ts_code))
        size[wi] = basic.total_mv
        pb[wi] = basic.pb
    return close, opening, size, pb


def apply_halts(events, days, weeks, codes, eligible, opening, sell):
    """信号日剔除停牌股，成交按开收盘时点分别判断。"""
    events = events[
        (events.suspend_type == "S") & events.ts_code.isin(codes) & events.trade_date.isin(days)
    ]
    for timing, part in events.groupby("suspend_timing"):
        col = codes.get_indexer(part.ts_code)
        w = weeks.get_indexer(part.trade_date)
        eligible[w[w >= 0], col[w >= 0]] = False
        idx = (days.get_indexer(part.trade_date), col)
        spans = re.findall(r"(\d\d:\d\d)-(\d\d:\d\d)", timing)
        if not timing or any(a <= "09:30" <= b for a, b in spans):
            opening[idx] = np.nan
        if not timing or any(a <= "15:00" <= b for a, b in spans):
            sell[idx] = np.nan


def load_market(folder: Path) -> Market:
    cal = read_csv(folder, "交易日历")
    days = pd.Index(sorted(cal.loc[(cal.exchange == "SSE") & (cal.is_open == "1"), "cal_date"]))
    if not days.is_unique or set(days) != set(
        cal.loc[(cal.exchange == "SZSE") & (cal.is_open == "1"), "cal_date"]
    ):
        raise ValueError("沪深交易日历不一致或日期重复")
    groups = pd.Series(np.arange(len(days)), index=pd.to_datetime(days)).resample("W-FRI")
    first = groups.min().dropna().astype(int).to_numpy()
    last = groups.max().dropna().astype(int).to_numpy()
    weeks = days[last]
    stocks = (
        read_csv(folder, "股票上市退市名单")
        .set_index("ts_code", verify_integrity=True)
        .sort_index()
    )
    codes = stocks.index
    close, opening, size, pb = read_prices(folder, days, codes, weeks)
    bj = stocks.exchange.eq("BSE").to_numpy()
    for j in np.flatnonzero(bj):
        close[: days.searchsorted(max("20211115", stocks.list_date.iloc[j])), j] = np.nan
    age = (
        (pd.to_datetime(stocks.list_date) + pd.DateOffset(years=1))
        .dt.strftime("%Y%m%d")
        .to_numpy(dtype="U8")
    )
    delist = stocks.delist_date.replace("", "99999999").to_numpy(dtype="U8")
    date = weeks.to_numpy(dtype="U8")[:, None]
    eligible = (date >= age) & (date < delist) & np.isfinite(close[last])
    st = read_csv(folder, "每周历史ST名单")
    st = st[st.ts_code.isin(codes) & st.trade_date.isin(weeks)]
    eligible[weeks.get_indexer(st.trade_date), codes.get_indexer(st.ts_code)] = False
    sell = close.copy()
    apply_halts(read_csv(folder, "历史停复牌"), days, weeks, codes, eligible, opening, sell)
    sector = np.full(size.shape, -1, dtype=np.int16)
    sw = read_csv(folder, "申万一级历史行业")
    sw["industry_id"] = pd.factorize(sw.l1_name, sort=True)[0]
    for row in sw.itertuples():
        if row.ts_code in codes:
            lo = weeks.searchsorted(row.in_date)
            hi = weeks.searchsorted(row.out_date or "99999999", side="right")
            sector[lo:hi, codes.get_loc(row.ts_code)] = row.industry_id
    index = read_csv(folder, "沪深300指数日线").set_index("trade_date", verify_integrity=True)
    bench = index.loc[weeks, "close"].to_numpy(float)
    return Market(
        days,
        codes,
        first,
        last,
        close,
        opening,
        sell,
        size,
        pb,
        sector,
        eligible,
        bj,
        delist,
        bench,
    )
