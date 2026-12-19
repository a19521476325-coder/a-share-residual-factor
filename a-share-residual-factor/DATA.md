# 数据格式

## 汇总数据

`examples/weekly.csv` 仅含历史实验产生的 727 行周度汇总指标，不含个股行情、证券代码或逐笔持仓。日期为 YYYYMMDD，收益率均为小数，0.01 表示 1%。

| 列名 | 含义 |
| --- | --- |
| signal_date、buy_date、end_date | 信号日、计划买入日、持有周末日 |
| shsz_count、all_count、selected | 沪深排序数、全 A 共同候选数、每个模型的目标入选数 |
| pairs、rank_ic | 有效配对股票数、因子与下一持有周收益的秩相关 |
| slope_bp、r_squared | 每单位 F 对应的预测斜率（基点）、周度预测回归决定系数 |
| g1 至 g5 | 按 F 升序划分的五组周收益 |
| benchmark | 沪深 300 价格指数周收益 |
| gross_base、gross_extended | 双因子和三因子组合的扣费前周收益 |
| net_base、net_extended | 两种组合扣费后的周收益 |
| 上述四个组合列加 _turnover | 买卖成交额之和除以该周期初净值 |

## 本地行情输入

`full` 使用按 Tushare 字段整理的本地数据。所有日期字段为八位字符串，股票代码保留前导零与交易所后缀。CSV 使用 UTF-8。行情自 2007 年开始预热，截止 2024 年 3 月。仅在本地提供有权使用的数据，无需将原始文件上传到仓库。

| CSV 文件 | 必需字段 |
| --- | --- |
| 交易日历.csv | exchange, cal_date, is_open |
| 股票上市退市名单.csv | ts_code, exchange, list_date, delist_date |
| 每周历史ST名单.csv | ts_code, trade_date |
| 历史停复牌.csv | ts_code, trade_date, suspend_type, suspend_timing |
| 申万一级历史行业.csv | ts_code, l1_name, in_date, out_date |
| 沪深300指数日线.csv | trade_date, close |

交易日历包含 SSE 和 SZSE，开市标记为 1。证券交易所取 SSE、SZSE、BSE。未退市或行业归属仍有效时，结束日期留空。历史 ST 名单列出各信号日受风险警示的股票。停牌记录以 S 标识，空停牌时段按全天处理，日内时段按 HH:MM-HH:MM 读取。行业区间含起止日。指数文件只保留沪深 300。

另需三个子目录，各含 2007.parquet 至 2024.parquet，每年一份。2024 年截到 3 月最后一个交易日。主键为字符串 ts_code 和 trade_date，以下指标列为数值型。

| 子目录 | 指标字段 | 日期 |
| --- | --- | --- |
| 个股日线 | open, close | 每个交易日 |
| 每日复权因子 | adj_factor | 每个交易日 |
| 每周市值与市净率 | total_mv, pb | 每周最后一个交易日 |

## 输出文件

| 文件 | 主要内容 |
| --- | --- |
| weekly.csv | 与示例相同结构的逐周指标 |
| sample_sizes.csv | 候选与入选数量分位数 |
| performance.csv | 年化收益、年化波动、夏普比率、最大回撤和期末净值 |
| annual.csv、nav.csv | 分年复利收益、各周末组合净值 |
| inference.csv | Rank IC、预测斜率及收益差的均值、HAC 标准误、t 值和 95% 置信区间 |
| excess.csv | 年化收益率之差（百分点）、周均收益差（基点）、周度胜率 |
| groups.png、models.png | 五分组净值、扣费前双因子与三因子组合及沪深 300 净值 |

`_bp` 表示基点，`_pp` 表示百分点。年化收益差为两条净值曲线分别年化后的差值。最大回撤为负数，基于周末净值计算。
