"""从周度汇总重算绩效，或从本地行情独立回测。"""

import argparse
from pathlib import Path
import pandas as pd
from .market import load_market
from .portfolio import simulate

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["verify", "full"], nargs="?", default="verify")
    parser.add_argument("--data", type=Path, help="含交易日历.csv 的本地行情目录")
    parser.add_argument("--out", type=Path, help="输出目录，默认 outputs/<mode>")
    args = parser.parse_args()
    out = args.out or ROOT / "outputs" / args.mode
    if out.resolve() == (ROOT / "examples").resolve():
        parser.error("请使用独立的输出目录")
    if args.mode == "full":
        if not args.data or not (args.data / "交易日历.csv").is_file():
            parser.error("请通过 --data 指定含交易日历.csv 的本地行情目录")
        weekly = simulate(load_market(args.data))
    else:
        if args.data:
            parser.error("--data 仅用于 full 模式")
        weekly = pd.read_csv(ROOT / "examples" / "weekly.csv")
    out.mkdir(exist_ok=True, parents=True)
    weekly.to_csv(out / "weekly.csv", index=False)
    from .metrics import evaluate
    from .plots import plot_nav

    evaluate(weekly, out)
    plot_nav(weekly, out)
    print(f"{len(weekly)} 个持有周，输出目录 {out}")
