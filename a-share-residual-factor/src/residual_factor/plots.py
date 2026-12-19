"""周度组合净值，缺少中文字体时自动切换英文图例。"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as dates
from matplotlib import font_manager
import numpy as np
import pandas as pd
from .portfolio import GROUPS


def plot_nav(data, out):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(
        (
            f
            for f in (
                "Songti SC",
                "PingFang SC",
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "Source Han Sans SC",
            )
            if f in fonts
        ),
        None,
    )
    x = pd.to_datetime(
        [str(data.signal_date.iloc[0]), *data.end_date.astype(str)], format="%Y%m%d"
    )
    charts = [
        (
            "groups",
            GROUPS,
            (
                ["G1 低残差", "G2", "G3", "G4", "G5 高残差"]
                if font
                else ["G1 Low", "G2", "G3", "G4", "G5 High"]
            ),
            ["#00576a", "#537952", "#c08b34", "#827a97", "#a34442"],
        ),
        (
            "models",
            ["gross_extended", "gross_base", "benchmark"],
            (
                ["三因子扩展模型", "双因子基准模型", "沪深300"]
                if font
                else ["Three factors", "Two factors", "CSI 300"]
            ),
            ["#00576a", "#ae6b35", "#5b6676"],
        ),
    ]
    with plt.rc_context({"font.family": font or "DejaVu Sans", "axes.unicode_minus": False}):
        for stem, cols, labels, colors in charts:
            fig, ax = plt.subplots(figsize=(8.2, 3.45), layout="constrained")
            for k, label, c in zip(cols, labels, colors):
                ax.plot(x, np.r_[1, (1 + data[k]).cumprod()], lw=1.4, label=label, color=c)
            ax.set_yscale("log")
            lo, hi = ax.get_ylim()
            ticks = [v for v in [0.5, 1, 2, 5, 10, 20, 50] if lo <= v <= hi]
            ax.set_yticks(ticks, labels=[str(v) for v in ticks])
            ax.set_ylabel("组合净值（对数刻度）" if font else "NAV (log scale)")
            ax.xaxis.set_major_locator(dates.YearLocator(2))
            ax.xaxis.set_major_formatter(dates.DateFormatter("%Y"))
            ax.grid(axis="y", alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(
                loc="lower left",
                bbox_to_anchor=(0, 1),
                ncol=len(cols),
                frameon=False,
                fontsize=9,
            )
            fig.savefig(out / (stem + ".png"), dpi=220)
            plt.close(fig)
