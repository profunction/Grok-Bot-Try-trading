# Kronos K 线分析与预测

用清华大学开源的 K 线基础模型 [Kronos](https://github.com/shiyu-coder/Kronos) 在本机做行情预测。默认模型是 **Kronos-small**，在 CPU 上就能跑；机器上有 CUDA 或 Apple MPS 时会自动用上。

它做四件事：拉取 OHLCV K 线、用 `KronosPredictor` 抽样多条路径、给出方向 / 预期涨跌幅 / 置信度，以及一段向前滚动的回测，用来和「收盘价不变」这种朴素基线比一比。

## 免责声明

**这不是投资建议。** Kronos 的输出是模型预测，可以错，而且经常错。下面那次 BTC/USDT 的短回测里，模型的价格误差比「未来收盘价等于最后一根收盘价」更差。不要把方向、涨跌幅或置信度当成下单依据，更不要把它当成交易机器人的唯一信号。

加密货币、股票和黄金价格波动很大。使用本工具产生的任何盈亏，都由使用者自己承担。

## 安装

需要 Python 3.10 或更高版本。在仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Linux 上如果只想装 CPU 版 PyTorch（体积更小），先装 torch，再装其余依赖：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

macOS（含 Apple 芯片）直接 `pip install -r requirements.txt`。官方 torch 轮子自带 MPS，`--device auto` 会选 `mps`。MPS 上若某个算子报错，改用 `--device cpu`。

第一次预测会从 Hugging Face 下载 Kronos-small 和对应的 tokenizer（大约一百多 MB），缓存在本机。权重不在这个仓库里。

命令都在仓库根目录运行，这样 `python -m kronos_analysis` 才能找到包。

## 预测

```bash
python -m kronos_analysis predict --symbol BTC/USDT --timeframe 1h --pred-len 24
```

默认：模型 `small`，回看 400 根（不超过 Kronos-small / base 的 `max_context=512`），抽样 8 条路径，温度 1.0，`top_p=0.9`，随机种子 42。终端会打印摘要，并在 `outputs/` 写下 PNG 和 JSON。

常用参数：

| 参数 | 含义 |
| --- | --- |
| `--symbol` | `BTC/USDT`、`SOL/USDT`，或股票 / 黄金如 `AAPL`、`GC=F` |
| `--timeframe` | `1m` `5m` `15m` `30m` `1h` `2h` `4h` `6h` `8h` `12h` `1d` `1w` |
| `--pred-len` | 向后预测的 K 线根数 |
| `--lookback` | 送进模型的历史根数，超过该模型的 context 会被截成最近的一段 |
| `--samples` | 抽样路径数。至少 2 条才有置信度 |
| `--model` | `small`（默认）、`base`、`mini`。`mini` 的 context 是 2048，tokenizer 不同 |
| `--device` | `auto`、`cpu`、`cuda`、`mps` |
| `--market` | `auto`、`crypto`、`equity` |
| `--source` | `auto`，或指定 `binance` / `okx` / `kucoin` / `kraken` / `coinbase` / `yfinance` |
| `--json-out` / `--chart-out` | 输出路径 |
| `--print-json` | 摘要之后再把 JSON 打到标准输出，方便管道 |

股票和黄金示例：

```bash
python -m kronos_analysis predict --symbol GC=F --timeframe 1d --pred-len 5 --lookback 256
python -m kronos_analysis predict --symbol AAPL --timeframe 1d --pred-len 5 --lookback 256
```

## 回测

```bash
python -m kronos_analysis backtest \
  --symbol BTC/USDT --timeframe 1h \
  --lookback 400 --pred-len 12 --windows 6
```

向前滚动：每一窗用当时已经能看到的 `lookback` 根 K 线，预测后面 `pred_len` 根，再和真实收盘价比较。最后一窗预测的是样本里最新的那段。`--stride` 默认等于 `--pred-len`，窗口不重叠。每一窗的点预测是各条路径收盘价的中位数；默认 `--samples 1`，只抽一条路径。

这是烟雾检查，不是统计上站得住的研究。窗口少的时候，方向准确率抖动会很大。

## 怎么读输出

终端里和交易机器人相关的三行是：

- **Direction（方向）**：预测期末的中位数收盘价，相对最后一根已收盘 K 线，是涨（`up`）、跌（`down`）还是不变（`flat`）。
- **Expected move（预期涨跌幅）**：`(期末中位数收盘价 - 最后收盘价) / 最后收盘价`，单位是百分比。
- **Confidence（置信度）**：由样本的分歧算出来，不是模型给出的概率校准值。只有 `--samples` ≥ 2 才有数；只有 1 条路径时是 `n/a`，因为没有离散度可看。

置信度的算法：

```
agreement = 期末方向和中位数方向一致的路径占比
相对带宽 = (上轨 - 下轨) / |最后收盘价|
confidence = agreement × (1 - min(相对带宽 / 10%, 1))
```

上轨、下轨默认是收盘价样本的 10% 和 90% 分位。路径都同意方向、带宽又窄，置信度才高。带宽达到价格的 10% 或更宽时，置信度变成 0。它描述的是「这几条抽样是否挤在一起」，不是「这笔交易会赚钱的概率」。

图上左边是最近约 160 根历史 K 线，竖线右边是预测：蓝线是收盘价中位数，浅蓝带是分位区间。图里只画了最近一段，模型实际吃进去的是完整 lookback。

JSON（`schema_version: 1`）给后续机器人用。关键字段：

| 字段 | 含义 |
| --- | --- |
| `as_of` | 最后一根已收盘 K 线的开盘时间（UTC） |
| `last_close` | 这根 K 线的收盘价 |
| `source` | 实际用到的行情源 |
| `summary.direction` | `up` / `down` / `flat` |
| `summary.expected_pct_change` | 预期百分比变化 |
| `summary.confidence` | 上面的置信度，单样本时为 `null` |
| `summary.horizon_close_median` / `_lower` / `_upper` | 预测期末收盘价的中位数和区间 |
| `summary.horizon_sample_closes` | 每条路径在期末的收盘价 |
| `forecast[]` | 每一根预测 K 线的 OHLC、成交量、成交额，以及 `close_lower` / `close_upper` |
| `disclaimer` / `disclaimer_zh` | 免责声明 |

`forecast[].close` 是各路径的中位数。开高低若各自取中位数后不构成合法 K 线，会收成 `high >= max(open, close)`、`low <= min(open, close)`。时间戳一律是 UTC。

## 回测指标

- **方向准确率**：预测期末的涨跌方向是否和真实方向一致。50% 大约是抛硬币。
- **MAE**：预测收盘价和真实收盘价的绝对误差，路径 MAE 把每一窗的每一步合在一起算，horizon MAE 只看每一窗的最后一步。
- **MAPE**：同样的误差除以真实收盘价，再写成百分比。
- **Persistence（持久性基线）**：预测「后面每一根收盘价都等于窗口起点的最后收盘价」。
- **Skill**：`1 - 模型 MAE / 基线 MAE`。大于 0 表示模型比「价格不动」更接近真实价格；小于 0 表示更差。

## 数据从哪来

不需要 API key。

加密货币按顺序尝试：Binance 现货（`api.binance.com`，然后是公开行情镜像 `data-api.binance.vision`、`api1.binance.com`、`api.binance.us`）、OKX、KuCoin、Kraken、Coinbase，最后才是 yfinance 的 `BASE-USD`。`api.binance.com` 在部分地区会返回 451，工具会自动换源，终端里的 `Source` 会写明实际用的是哪一个。成交额优先用交易所的计价货币成交量；没有这一列时用成交量乘以价格近似。

股票、指数和黄金走 Yahoo Finance（yfinance）。`AAPL`、`GC=F`、`^GSPC`、`600519.SS` 会识别成权益类。`4h` 这类 Yahoo 没有的周期，会先拉 1 小时线再重采样。权益类的日线按工作日往后排；小时线会跳过周末，但不会模拟具体交易时段，送进模型的小时特征是 UTC。

尚未走完的那根 K 线会丢掉，预测从最后一根已收盘 K 线之后开始。

## 模型和设备

| 模型 | Tokenizer | 最大上下文 | 参数量（上游公布） |
| --- | --- | --- | --- |
| Kronos-mini | Kronos-Tokenizer-2k | 2048 | 4.1M |
| Kronos-small（默认） | Kronos-Tokenizer-base | 512 | 24.7M |
| Kronos-base | Kronos-Tokenizer-base | 512 | 102.3M |

`KronosPredictor` 负责归一化、自回归抽样和反归一化。上游的 `predict` 会把 `sample_count` 条路径平均成一条。本仓库在不改动抽样循环的前提下加了 `predict_paths`，把每条路径留下来，才能算中位数和分位带。模型以 `eval()` 运行，dropout 关闭。

`--device auto` 的顺序是 CUDA、MPS、CPU。

## 本次在 CPU 上的实测

时间是 2026-12-07。行情来自 `binance:data-api.binance.vision`。模型 `NeoQuasar/Kronos-small`，设备 CPU，种子 42。下面的数字就是这次跑出来的，不是示意。

预测命令等价于：

```bash
python -m kronos_analysis predict \
  --symbol BTC/USDT --timeframe 1h --pred-len 24 \
  --lookback 400 --samples 8 --seed 42
```

| 项 | 结果 |
| --- | --- |
| 截至 | 2026-12-07 03:00 UTC |
| 最后收盘价 | 47201.60 |
| 方向 | up |
| 预期变化 | +1.324% |
| 置信度 | 0.590（8 条路径里 87.5% 同向，10%–90% 带宽约为价格的 3.25%） |
| 24 小时后收盘价 | 中位数 47826.34，区间 47230.46 – 48765.57 |
| 耗时 | 7.9 秒 |

![BTC/USDT 1 小时预测](examples/sample_btc_usdt_1h.png)

原始 JSON 在 `examples/sample_btc_usdt_1h.json`。

回测：`lookback 400`，`pred_len 12`，6 个不重叠窗口，每窗 4 条路径取收盘价中位数。最新一窗的上下文结束于 2026-12-06 15:00 UTC，预测的是随后 12 根小时线，期末真实收盘价就是上面的 47201.60。

| 指标 | 模型 | 收盘价不变的基线 |
| --- | --- | --- |
| 期末方向准确率 | 50%（3/6） | 基线没有方向 |
| 路径 MAE | 2145.89 | 1418.90 |
| 路径 MAPE | 4.716% | 3.133% |
| 期末 MAE | 3513.76 | 2453.25 |
| 期末 MAPE | 7.824% | 5.481% |
| Skill（路径 / 期末） | -0.512 / -0.432 | 大于 0 才算胜过基线 |

6 个窗口里，模型 6 次都预测期末上涨。前三窗价格实际在跌（例如 12 月 4 日 15:00 那窗，最后收盘价 52050，模型看到约 52548，实际收到 44132），后三窗方向碰上了，但价格仍然偏高。**这次短回测里，模型没有胜过「价格不动」。** 完整逐窗数字在 `examples/sample_btc_usdt_1h_backtest.json`。耗时 13.2 秒。

同一环境下，`GC=F` 和 `AAPL` 的日线可以通过 yfinance 取到；上面的正式结果只覆盖 BTC/USDT 小时线。

## 多模型对比（2026 年末的开源权重）

上一轮里 Kronos-base 在六组行情上的价格误差都比 Kronos-small 差，均值回归也稳定地更差，已经从代码里拿掉。Chronos-Bolt 和 TimesFM 2.5 换成了各自的新版本，不再并列保留。Moirai 的安装桩也删了。

这一轮实际跑完的模型：

| 名称 | 检查点 | 说明 |
| --- | --- | --- |
| `kronos-small` | `NeoQuasar/Kronos-small` | 1 条抽样路径 |
| `chronos-2` / `chronos-2-cov` | `amazon/chronos-2` | 120M，Apache-2.0。点预测是 0.5 分位。`-cov` 把成交量和资金费率当作**只在过去已知**的协变量 |
| `tirex-2` / `tirex-2-cov` | `NX-AI/TiRex-2` | Apache-2.0。Linux 上第一次推理会编译内核，需要 Python 开发头文件 |
| `t0-gamma` / `t0-gamma-cov` | `theforecastingcompany/t0-gamma` | 约 256M，Apache-2.0。过去协变量是额外的上下文变量，不当作未来已知 |
| `timestral-28m` / `timestral-28m-cov` | `mistralai/Timestral-28M` | 五个尺寸里选 28M，CPU 上能跑完整网格。123M 和 209M 也能在 CPU 上跑，这次没有再跑一遍 |
| `timesfm-3` / `timesfm-3-cov` | `google/timesfm-3.0-pytorch` | **权重是非商业许可**，只能用于研究和非生产对比。PyPI 上的 `timesfm==3.0.2` 不含 `timesfm3` 模块，安装用的是带这个模块的 Git 提交 |
| `toto-4m` | `Datadog/Toto-2.0-4m` | Toto 2.0 的最小档。公开接口把额外通道当成要一起预测的变量，不是单独的过去协变量，所以没有 `-cov` |
| `flat` / `momentum` / `ets` | 无权重 | 收盘价不变、近期收益率外推、按窗口拟合的 Holt 线性平滑 |

带 `-cov` 的模型用两列过去协变量：K 线成交量，以及 USDT 永续资金费率。币安合约实时接口在这里被地区限制，费率来自 `data.binance.vision` 的月度资金费归档，缺的尾部用 OKX `*-USDT-SWAP` 补上，再按 K 线开盘时间向后填充。资金费率和成交量都**不知道未来**，没有被当成已知未来协变量。

```bash
python -m kronos_analysis compare \
  --symbols BTC/USDT,SOL/USDT --timeframes 1h,4h,1d \
  --windows 120 --val-windows 40 --lookback 256 --pred-len 6 --stride 6
```

协议和上一轮一样：每组 1216 根 K 线，前 40 窗只拟合权重，后 120 个不重叠窗口计分。预测长度 6。权重非负且和为 1，拟合时看不到测试段。`flat` 不进集成。方向检验是双侧二项检验，零假设为 50%。108 次检验没有做多重比较校正；Bonferroni 门槛大约是 0.00046。交易复利按每笔往返 8 个基点扣费。

**没有模型在有意义的程度上胜过「收盘价不变」。** 六组平均下来，期末 skill 最好的是 Timestral-28M，均值 **-0.008**（最好的一组 +0.019，最差 -0.022）。集成平均是 -0.013，TiRex-2 是 -0.020。全部模型的六组均值都是负的。正的 skill 只出现在 SOL 上，而且都很小：最大是 SOL 1 小时集成平均的 **+0.022**。Kronos-small 仍然是价格误差最差的一档，六组均值 -0.53。

协变量没有帮上忙。除了 TiRex（有协变量和没协变量的平均 skill 只差 0.0004），每一对 `-cov` 的平均 skill 都更差。

方向上，未校正时有 10/108 个检验和 50% 不同。其中更好的是 SOL 1 小时：TimesFM 3 准确率 61.7%（p = 0.013），Timestral-28M 和集成中位数 60.0%（p = 0.035），加权集成 60.8%（p = 0.022）。更差的集中在 BTC 日线，例如 Timestral-28M 37.5%（p = 0.008）。校正之后一个都不显著。这些方向优势也没有变成稳定的价格优势。

下面每格是「方向准确率 / 期末 skill」。

| 模型 | 六组平均 skill | BTC 1h | BTC 4h | BTC 1d | SOL 1h | SOL 4h | SOL 1d |
| --- | --- | --- | --- | --- | --- | --- | --- |
| timestral-28m | -0.008 | 46.7% / -0.016 | 41.7% / -0.019 | 37.5% / -0.010 | 60.0% / +0.019 | 47.5% / -0.022 | 55.8% / +0.002 |
| 集成平均 | -0.013 | 50.0% / -0.013 | 47.5% / -0.033 | 50.0% / -0.005 | 58.3% / +0.022 | 43.3% / -0.049 | 54.2% / +0.003 |
| 集成中位数 | -0.015 | 49.2% / -0.022 | 44.2% / -0.033 | 39.2% / -0.018 | 60.0% / +0.019 | 49.2% / -0.037 | 54.2% / +0.001 |
| tirex-2 | -0.020 | 50.0% / -0.042 | 44.2% / -0.041 | 43.3% / -0.009 | 52.5% / +0.007 | 48.3% / -0.040 | 54.2% / +0.005 |
| ets | -0.030 | 55.8% / -0.020 | 49.2% / -0.062 | 50.0% / -0.019 | 55.8% / -0.026 | 49.2% / -0.035 | 47.5% / -0.015 |
| toto-4m | -0.040 | 43.3% / -0.066 | 45.8% / -0.052 | 51.7% / -0.022 | 49.2% / -0.026 | 44.2% / -0.067 | 53.3% / -0.004 |
| chronos-2 | -0.047 | 50.8% / -0.041 | 43.3% / -0.098 | 38.3% / -0.047 | 55.0% / -0.003 | 51.7% / -0.068 | 43.3% / -0.026 |
| timesfm-3 | -0.060 | 50.0% / -0.054 | 50.8% / -0.052 | 42.5% / -0.072 | 61.7% / +0.009 | 47.5% / -0.123 | 45.0% / -0.066 |
| kronos-small | -0.528 | 48.3% / -0.287 | 44.2% / -0.649 | 58.3% / -0.683 | 53.3% / -0.230 | 49.2% / -0.692 | 56.7% / -0.629 |

协变量版本的六组平均 skill：TiRex -0.020，Timestral -0.022，Chronos-2 -0.054，t0-gamma -0.057，TimesFM 3 -0.075。完整逐格数字，包括扣费后的复利，在 `examples/model_comparison.json`。

这六段测试的买入持有复利大约是 BTC -37%、-27%、-56%，SOL -31%、-19%、-72%。下跌行情里，做空可以做出正的复利，同时价格预测仍然比「不动」差。SOL 日线上 Kronos-small 扣费后净复利仍约 +151%，期末 skill 却是 -0.629，方向 p 值 0.17。

![新一轮 skill 和方向准确率](examples/model_comparison.png)

```bash
python -m kronos_analysis predict --symbol BTC/USDT --timeframe 1h --pred-len 6 \
  --models kronos-small,chronos-2,timestral-28m,ets
```

## 堆叠模型、置信度覆盖率，以及新闻情绪

上一节是「每个基础模型单独计分，集成是简单平均」。这一节把那些已经缓存的预测收成一个岭回归，并加上只使用当时已经发布的新闻和仓位数据。惩罚系数、特征名单和「只做最有信心的一半」都是跑之前写死的，没有按测试准确率再调。

基础预测来自同一批缓存：Kronos-small、Timestral-28M、TiRex-2、Chronos-2、t0-gamma、TimesFM 3（非商业许可）、Toto 2.0-4m，再加上 flat 和 momentum。160 个窗口分成 16 个预热、120 个测试、最后 24 个冻结的留出段。测试窗的模型只用更早的窗口重训。留出段的模型在留出段开始前拟合一次，里面不再更新。窗口不重叠，所以前一窗的真实收益在本窗起点已经知道，可以当作滞后误差，不能当作本窗的标签。

特征分两层。价格层是各模型的预测收益、它们的离散度、24 根已实现波动、24 根趋势、成交量变化、当时的资金费率，以及上一窗各模型的绝对误差。新闻层在此之上加恐惧贪婪指数（当天的值要到下一天才用）、维基百科浏览量变化、OKX 的持仓量和多空账户比（日频桶按当天结束后才可见）、以及头条情绪的均值、变化和新闻条数。情绪模型是 FinBERT（`ProsusAI/finbert`）、CryptoBERT（`kk08/CryptoBERT`）和 `freeweight/crypto-sentiment-small`。事先指定的新闻表示是这三个的平均，不是事后挑准的那个。FinGPT 的情绪权重是 7B–13B，CPU 上不跑。Qwen2.5-0.5B 能在 CPU 上加载，但这批头条超过 80 条，生成式打分没有跑完，记为跳过。

头条来自 Hacker News 的公开搜索（每月最多 50 条，BTC 1408 条、SOL 266 条，是样本不是全量）。GDELT 的文档接口在这台机器上返回 429，历史头条没有用上。Reddit 搜索返回 403。CryptoCompare / CoinDesk 的新闻接口现在要密钥。Google Trends 没有稳定的免密钥历史接口，注意力用的是维基百科浏览量。

这和 TradingAgents 的想法一样：技术、情绪、仓位分开，再合成。合成器用的是岭回归，接近 Qlib 里那种过去特征上的线性 alpha，没有把 Qlib 整套搬进来。交易规则是固定的方向加 8 个基点，不是 FinRL 的策略学习。

```bash
python -m kronos_analysis stack
python -m kronos_analysis signal --symbol BTC/USDT --timeframe 1h
```

这一次的 120 个测试窗是 160 窗里的中间一段，不是上一节「最后 120 窗」那一段。小时线测试大约是 2026-11-01 到 2026-11-30，留出段是 2026-12-01 到 2026-12-06。所以下面 Timestral 的数字和上一节不完全相同。

**堆叠模型没有胜过「收盘价不变」，也没有胜过简单平均。** 六组测试的平均期末 skill：Timestral-28M **-0.008**，基础模型简单平均 **-0.034**，只有价格特征的岭回归 **-0.137**，加上新闻层 **-0.330**。新闻层在六组测试上的 skill 都比价格层更差。三个情绪模型各自再跑一遍，测试 skill 也都是负的，而且每一组都比「不加新闻」更差。因此没有从测试集里挑一个情绪模型来当赢家。留出段上，价格层平均 skill **-0.196**，新闻层 **-0.300**。留出段里唯一略高于 0 的是 BTC 日线价格层 **+0.005**，同一模型在测试段是 -0.080，不能当成有效改进。

事先指定的操作点是「只做信心最高的 50%」。新闻层在这个点上的测试方向准确率是：BTC 1 小时 40.0%（60 笔，p = 0.155），BTC 4 小时 43.3%（p = 0.366），BTC 日线 40.0%（p = 0.155），SOL 1 小时 38.3%（p = 0.092），SOL 4 小时 55.0%（p = 0.519），SOL 日线 31.7%（p = 0.006，比 50% 更差）。没有一组在样本不少于 30 的前提下显著高于 50%。完整曲线里，测试集上样本不少于 30 的最高准确率是 BTC 日线价格层、信心最高的一半，**58.3%**（60 笔，p = 0.245）。留出段上 BTC 日线价格层全部 24 笔的准确率是 75%（p = 0.023），笔数不够 30，而且同一模型的测试准确率只有 52.5%。**没有任何一个预列比例在样本不少于 30 时接近 80%。** 更有信心的子集经常更差，例如 BTC 1 小时价格层的前 50% 只有 33.3%（p = 0.013）。

这些 p 值都没有做校正。预列的检验族是 6 组行情 × 测试/留出 × 5 个比例 × 价格层和新闻层，Bonferroni 门槛是 0.05/120 ≈ 0.00042。上面最小的 p 值也高于这条线。

10%–90% 区间用预测绝对收益换算成标准差。BTC 1 小时新闻层的覆盖率是 49%，同样窗口上用过去 24 根收益率缩放的区间覆盖率是 81%。其余几组也是滚动波动更接近 80% 的目标覆盖，堆叠模型的区间偏窄。

扣费后的复利里有正数，例如 BTC 日线价格层测试段约 +64%，但 skill 是 -0.080，方向 p 值 0.65。下跌行情里做空可以赚钱，同时价格预测仍然比「不动」差。

![堆叠模型的测试 skill，以及新闻层的准确率-覆盖率曲线](examples/stack_comparison.png)

逐格数字在 `examples/stack_comparison.json`。`signal` 会用已经结束的缓存窗口拟合岭回归，再对最新一根 K 线跑一遍基础模型，并拉取当时已经发布的头条。信心低于训练集中位数时输出 `no-trade`。

2026-12-07 这次现算的 BTC/USDT 1 小时信号：最后一根 K 线开盘于 04:00 UTC，收盘价 47517.21，预期涨幅 +1.03%，10%–90% 价格区间 42766–53245，信心 0.119，低于训练集中位数 0.334，所以输出 `no-trade`。JSON 在 `examples/stack_signal_btc_usdt_1h.json`。这个区间比滚动波动宽得多，和上面「堆叠区间没有校准好」是同一件事。

## X 情绪文件和 Glassnode 短样本

Jeffrey 提供了两份已经算好的日频文件，原样放在 `data/external/`，数值没有改过。

- `x_sentiment_BTC.csv`、`x_sentiment_SOL.csv`：2026-08-09 到 2026-12-06，各 120 天。约每天 21 条英文帖，ElKulako/cryptobert 的 `ms`（看涨减看跌）和 `ews`（按互动加权），以及 cardiffnlp twitter-roberta 的 `rob`。
- `glassnode_BTC_daily.csv`、`glassnode_SOL_daily.csv`：只有 2026-11-06 到 2026-12-06 这 31 天。接口只给了最近 30 天左右，所以**不进长回测**。

X 的用法事先定死。日线 K 线用前一个交易日的情绪（11 月 30 日那根日线看到的是 11 月 29 日）。1 小时和 4 小时只向前填充已经结束的那个 UTC 日：11 月 30 日 22:00 仍用 11 月 29 日，12 月 1 日 00:00 才用 11 月 30 日。SOL 的 `pos` / `ms` 在 10 月之后漂移，文件说明里写了这是抽样造成的，所以主特征是日变化和 14 日 z 分数，不是原始水平。水平值另外记了一列，测试集上更好也不会改主特征。

缓存里能对上这份文件的窗口：1 小时 160 个（测试 120），4 小时 119 个（测试 79），日线只有 19 个（测试 7，留出 4）。日线不够做和上一节一样的 120 窗岭回归，8 行训练对二十多个特征，误差会爆。下面四组小时线才是能和 Timestral 比的样本。

```bash
python -m kronos_analysis xstack
```

四组小时线测试的平均期末 skill：Timestral-28M **−0.006**，基础模型简单平均 **−0.041**，价格岭回归 **−0.170**，价格加 X 的变化和 z 分数 **−0.259**，再加原来的新闻和仓位 **−0.356**。X 的原始水平是 **−0.209**，同样差于「不加 X」，也没有被选成赢家。**没有一组胜过收盘价不变，也没有胜过 Timestral。** 加上 X 之后，六组里每一组的测试 skill 都比价格层更差（日线那组本来就已经在 −1 附近）。

方向上，样本不少于 30 的最高准确率是 SOL 4 小时、X 变化那一层的全部 79 笔，**65.8%**（p = 0.007），同一格 skill 是 −0.158。它的前 50% 是 67.5%（40 笔，p = 0.038）。留出段是 62.5%（24 笔，p = 0.31），skill 仍是 −0.113。SOL 1 小时 Timestral 是 60.8%（120 笔，p = 0.022），skill 只有 +0.017。日线 SOL 上 Timestral 在 7 个测试窗里 7 次方向都对（p = 0.016），留出的 4 窗回到 50%。这些 p 值都没有过预列曲线的 Bonferroni 门槛 0.05/180 ≈ 0.00028。**没有任何一个预列比例在 30 笔以上接近 80%。**

Glassnode 单独做了次日方向，n = 29，没有拟合系数。BTC 上交易所余额、净流入、多头清算的变化和次日收益的相关系数大约是 −0.76、−0.69、−0.68，但方向一致率只有 45%、48%、41%，并没有高于 50%。这三天把相关性撑起来了：文件里 12 月 2 日收盘 58934.83，12 月 5 日收盘 43078.71，跌了 26.9%。拿掉 12 月 3–5 日之后，相关系数变成 −0.23、−0.19、−0.15，p 值都在 0.27 以上。SOL 的净流入变化方向一致率 65.5%（p = 0.14）。这是崩溃行情里的 29 个点，不是长样本上的信号。

`signal` 在 `data/external/x_sentiment_{BTC,SOL}.csv` 存在时，会把滞后一天的 X 变化放进岭回归；文件不在就退回原来的新闻层。Glassnode 只作为 JSON 里的 `glassnode` 字段附在信号旁边，`used_in_ridge` 是 false。

2026-12-07 07:00 UTC 那根 BTC 1 小时线用了 12 月 6 日的 X 行（`ms` 0.191，和文件一致）。输出是 long，预期 +3.3%，信心 0.412，刚过训练集中位数 0.394，区间 44569–54326，最后收盘价 47879.16。上面的回测没有显示这层模型比「不动」更准，所以这条 long 不是边缘被确认了，只是命令当时的输出。JSON 在 `examples/stack_signal_btc_usdt_1h.json`。

图表在 `examples/x_sentiment_comparison.png`，逐格数字在 `examples/x_sentiment_comparison.json`。

如果要接付费数据，设置环境变量即可，没有密钥时这些源是空的，不会填假数据：

| 环境变量 | 接上之后能补什么 |
| --- | --- |
| `CRYPTOPANIC_API_KEY` | CryptoPanic 新闻流和社区投票 |
| `SANTIMENT_API_KEY` | Santiment 的社交声量和情绪历史 |
| `LUNARCRUSH_API_KEY` | LunarCrush 的社交热度和 Galaxy Score |
| `GLASSNODE_API_KEY` | Glassnode 链上数据，例如交易所流入和活跃地址 |
| `COINGLASS_API_KEY` | CoinGlass 的汇总持仓量和清算 |
| `CRYPTOCOMPARE_API_KEY` | CoinDesk / CryptoCompare 新闻。公开新闻接口现在没有密钥会返回 401 |

## Timestral-28M 的四种改法

基线仍是 `mistralai/Timestral-28M`，上下文 256，和上一轮同一套 160 个窗口：前 40 个只用来定阈值，后 120 个是测试，其中最后 24 个是留出段。留出段不参与选阈值。CPU 上把六个序列、四种上下文长度都跑完大约 44 秒。SOL 日线历史不够 2048 根，那种上下文是 0/160，1024 根只有 129/160。

装好的 Timestral 包只有推理，没有损失函数，也没有 LoRA。权重微调要重写它的分块解码，这里没有做。能做的最轻版本是一个仿射头：`a + b × 预测收益`，只在更早的窗口上拟合，留出段开始前冻结，并往 `a=0、b=1` 收缩。

另外三种是：256/512/1024/2048 的均值和中位数；用验证集残差做分割共形，以及模型自己的 10%–90% 区间，区间不含 0 才发信号；用效率比、已实现波动、ADX 在验证集上切开，只保留验证 skill 更好的那一侧。组合是多上下文均值，再同时过效率比门和共形门。这些规则都是跑之前写死的。

六组平均的期末 skill（相对「收盘价不变」）。测试是 120 窗，留出是其中最后 24 窗。

| 变体 | 测试 skill | 留出 skill | 在做什么 |
| --- | --- | --- | --- |
| baseline | −0.007 | −0.005 | 每根都交易 |
| adapter | −0.016 | −0.004 | 仿射头，更差 |
| multi-mean | −0.003 | +0.001 | 四种上下文的平均 |
| multi-median | −0.002 | +0.002 | 四种上下文的中位数 |
| conformal | +0.001 | +0.004 | 几乎不发信号，等于预测不动 |
| conformal-online | +0.000 | +0.000 | 不发信号 |
| quantile | +0.000 | +0.000 | 10%–90% 区间从不离开 0 |
| regime-er | −0.001 | +0.004 | 事先规则选中的那个 |
| regime-rv | −0.005 | −0.001 | 波动门 |
| regime-adx | −0.004 | −0.009 | ADX 门 |
| combo | +0.000 | +0.000 | 不发信号 |

事先写好的采用规则是：留出 skill 必须高于基线，而且留出段之前的 96 个测试窗不能更差；并列时留出 skill 最高的留下。按这个规则留下的是 `regime-er`。它的留出 skill 是 +0.004，基线是 −0.005。这个差距主要来自少做交易（预测成「不动」），不是方向更准。它在留出段里真正发出的信号，方向准确率是 22%、50%、25%、53%、38%、65%，没有一组显著高于 50%。共形和分位数门能「赢」基线，只是因为它们几乎永远不发信号，skill 停在 0 附近，而基线略小于 0。

样本不少于 30 的最高方向准确率仍是 SOL 1 小时的基线和多上下文均值，**60.0%**（120 笔，p = 0.035）。Bonferroni 门槛是 0.05/132 ≈ 0.00038，过不了。没有任何预列切片在 30 笔以上接近 80%。模型自己的 10%–90% 区间在测试集上的覆盖率大约 78%–84%，但这些区间都盖住了 0，所以没有「区间已经离开 0」的信号。分割共形的覆盖率在小时线上只有大约 53%，区间偏窄，中心却离 0 太近，同样发不出信号。

```bash
python -m kronos_analysis timestral-upgrades
python -m kronos_analysis signal --forecaster timestral --symbol BTC/USDT --timeframe 1h
```

2026-12-07 08:00 UTC 的 BTC 1 小时线，采用的 `regime-er` 输出是 **no-trade**。同一根上 Timestral 自己的中位数预期是 +0.53%，10%–90% 收益区间 −3.5% 到 +4.3%，最后收盘价 48578.07。当前效率比不在验证集选中的那一侧，所以被挡住。JSON 和图表在 `examples/timestral_upgrades.json`、`examples/timestral_upgrades.png`。

## 波动率预测和按波动率定仓位

上面几节的结论一致：价格方向预测不过「收盘价不变」。这一节换一个目标，**只预测波动率**，再用它决定仓位大小和止损距离。波动率有很强的持续性，这一点在金融计量里早有共识，下面的结果也确认了。

```bash
python -m kronos_analysis vol-study
python -m kronos_analysis risk --symbol BTC/USDT --equity 10000 --risk-pct 1
```

不需要 GPU，也不需要下载模型权重。三个币种的完整研究在 CPU 上大约 25 秒。

### 协议（跑之前写死）

- 数据：币安现货 1 小时线，BTC、ETH、SOL 各 35000 根，2022-12-10 到 2026-12-06。按 UTC 自然日汇总成日频已实现方差（RV，当天 24 根小时对数收益的平方和）。少于 80% 根数的日子丢掉。
- 前 365 天只做预热，接下来 365 天是验证集（2023-12-10 到 2024-12-08），剩下约 727 天是测试集（2024-12-09 到 2026-12-06）。所有预测都是逐日向前滚动，只用当天收盘前已知的数据。
- 预测对象：下一天的 RV（h=1），以及未来 7 天的平均 RV（h=7）。
- 七个预测器：`naive`（昨天的 RV）、`roll30`（过去 30 天平均，也就是前面堆叠研究里覆盖率更好的「滚动波动」）、`ewma`（RiskMetrics，λ=0.94）、`garch`（GARCH(1,1)，每 30 天重估）、`har`（Corsi 的 HAR-RV，对数形式，日 / 7 日 / 30 日三档）、`shar`（把日 RV 拆成下跌和上涨半方差）、`combo`（har、shar、garch 的平均）。
- 损失函数是 QLIKE（RV 作为真值有噪声时仍然稳健）和对数方差的 MSE。和 `roll30` 比，用 Diebold-Mariano 检验，Newey-West 滞后 max(5, 2h)。
- 定仓位用哪个预测器，只看验证集上 h=1 的 QLIKE 最低者（不含 naive）。结果是 BTC 选 `combo`，ETH 和 SOL 选 `har`。
- 仓位规则：只做多，权重 = min(1, 目标年化波动 / 预测年化波动)，不加杠杆。目标波动取预热加验证期的日 RV 年化中位数（BTC 37%、ETH 44%、SOL 75%），看不到测试集。目标权重和当前（随价格漂移后的）权重差超过 0.10 才调仓，每次按成交额扣 10 个基点。
- 对照：买入持有，以及「固定权重 = 策略测试期平均权重」（同样的平均仓位，回撤比较才公平）。夏普差用平稳块自助法，平均块长 20 天，5000 次。三个币的夏普检验做 Bonferroni，门槛 0.05/3。

### 结果一：波动率是可以预测的

测试集上，下一天波动率的 QLIKE 相对 `roll30` 的改进（正数表示更准）：

| 模型 | BTC | ETH | SOL |
| --- | --- | --- | --- |
| har | **+20.8%**（p = 0.00004） | **+15.9%**（p = 0.00008） | **+24.2%**（p = 0.00012） |
| shar | +19.2%（p = 0.0001） | +15.8%（p = 0.0001） | +23.7%（p = 0.0001） |
| combo | +18.4%（p = 0.0009） | +16.2%（p = 0.0003） | +22.6%（p = 0.0001） |
| ewma | +7.0%（p = 0.13） | +3.0%（p = 0.47） | +7.0%（p = 0.15） |
| garch | +2.2%（p = 0.72） | −13.8%（p = 0.12） | −19.4%（p = 0.08） |
| naive | −64% | −68% | −39% |

HAR 家族在三个币上都比滚动 30 日波动准 16%–24%，p 值都低于按 3 币 × 2 个预测长度算的 Bonferroni 门槛 0.05/6 ≈ 0.0083。这是本仓库第一个在样本外、经多重比较校正后仍然显著的结果。验证集上的排序和测试集一致，没有靠事后挑选。

未来 7 天：HAR 和 SHAR 仍然好约 20%–25%，但 p 值在 0.012–0.074 之间，校正后不显著。

用预测波动画的 80% 区间，测试集上下一天收益落在区间内的比例是 82%–86%，95% 区间是 92%–95%。三倍标准差以外的日子占 1.1%–1.8%，正态分布下应该是 0.3%，尾部明显更肥。所以止损要放宽，不能只按正态算。

### 结果二：按波动率定仓位，减小的是伤害，不是增加收益

测试期两年里三个币都在跌：买入持有 BTC −54%、ETH −64%、SOL −74%。只做多的策略不可能在这种行情里赚钱，下面比的是**跌的时候少受多少伤**。

| | BTC | ETH | SOL |
| --- | --- | --- | --- |
| 最大回撤：买入持有 / 同平均仓位 / 波动目标 | −65% / −58% / **−53%** | −72% / −58% / **−58%** | −78% / −74% / **−74%** |
| 最差单日：买入持有 / 波动目标 | −14.0% / **−8.1%** | −15.0% / **−9.4%** | −20.5% / **−15.6%** |
| 30 日滚动年化波动的 10%–90% 区间：买入持有 / 波动目标 | 31–58% / **29–40%** | 44–84% / **38–48%** | 51–100% / **49–76%** |
| 夏普：买入持有 / 波动目标 | −0.64 / −0.62 | −0.41 / −0.41 | −0.50 / −0.57 |
| 夏普差的 95% 区间 | [−0.22, +0.21] | [−0.29, +0.26] | [−0.28, +0.14] |
| 平均仓位 / 每年换手 | 0.83 / 16 倍 | 0.72 / 20 倍 | 0.91 / 13 倍 |

- **夏普没有改善**，三个区间都包含 0。按波动定仓位不会凭空创造收益，这和学术上「波动管理组合」能提高夏普的说法在这段样本里对不上。
- **最差单日亏损大约少了三分之一到四成**，波动也平稳得多（BTC 的波动区间从 31–58% 收窄到 29–40%）。这是这一层真正有用的地方：账户波动可控，杠杆和止损才有意义。
- 回撤的改善大部分来自平均仓位更低：和「同平均仓位的固定权重」比，BTC 少了约 5 个百分点，ETH 和 SOL 几乎一样。

![波动率预测、权益曲线和回撤](examples/vol_study.png)

逐格数字在 `examples/vol_study.json`。

### 实时风控：`risk`

`risk` 拉最近两年的小时线，只用已经结束的 UTC 日，输出下一天的波动、波动目标下的仓位权重、按标准差算的止损位，以及给定账户和单笔风险时的头寸大小。

2026-12-07 这次实测（数据截至 12 月 6 日收盘）：

```
BTC/USDT  as of end of 2026-12-06 UTC  (binance:data-api.binance.vision)
  Last close:        46428.74
  Next-day vol:      5.10%  (97% annualized, har)
  Next 7 days:       78% annualized
  Regime:            high (97th percentile)
  80% range:         43490.73 - 49565.23
  Vol-target weight: 0.36  (target 35%, cap 1)
  Stop (2 SD):       10.74%  long 41925.76 / short 51415.36
  Size:              0.0222075 units, notional 1031.07, loss at stop 100.00 (limited by risk)
```

意思是：现在 BTC 的预测波动处于过去两年的第 97 百分位。按 35% 的目标波动，仓位只该是平时的 36%。如果一万美元的账户每笔只愿意亏 1%（100 美元），2 倍标准差的止损要放在 10.7% 以外，头寸大约是 1031 美元。JSON 在 `examples/risk_btc_usdt.json`。

| 参数 | 含义 |
| --- | --- |
| `--model` | 默认 `har`。也可以是 `naive` `roll30` `ewma` `garch` `shar` `combo` |
| `--target-vol` | 年化目标波动，如 `0.4`。默认取该币种历史日 RV 的年化中位数 |
| `--stop-sd` | 止损距离是下一天标准差的几倍，默认 2。尾部比正态肥，不建议低于 2 |
| `--cap` | 最大权重，默认 1（不加杠杆） |
| `--equity` / `--risk-pct` | 账户金额和单笔可承受亏损的百分比，两个一起给才会算头寸 |

这一层只管「下多大的仓、止损放多远」，**不判断方向**。方向信号如果要接进来，应当先单独证明它有效，前面几节说明目前还没有。

## 测试

```bash
pytest
```

测试覆盖时间戳、行情解析（含 KuCoin 那套 open/close/high/low 列顺序）、置信度和 MAE/MAPE/skill、K 线合法性、CLI 参数、岭回归不会用到尚未发生的标签、头条和恐惧贪婪指数的发布时间、Timestral 仿射头和状态门不会读到当前标签、各个波动率预测器改动未来数据时历史预测不变、仓位回测用的是收益发生前定下的权重，以及 vendored Kronos 能导入、`predict_paths` 存在。测试不下载权重，也不访问网络。

## 归因和许可

`third_party/kronos/model/` 来自 [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos)，MIT 许可，版权所有 (c) 2025 ShiYu。全文见 `third_party/kronos/LICENSE`，改动说明见 `third_party/kronos/ATTRIBUTION.md`。`module.py` 未改。`kronos.py` 只改了两处：用相对导入代替原来的 `sys.path`，以及增加 `return_samples` / `predict_paths`，使多条抽样路径可以单独留下。上游 `predict` 仍然返回平均路径。

权重来自 Hugging Face：

- [NeoQuasar/Kronos-small](https://huggingface.co/NeoQuasar/Kronos-small)
- [NeoQuasar/Kronos-base](https://huggingface.co/NeoQuasar/Kronos-base)
- [NeoQuasar/Kronos-Tokenizer-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base)

论文：Yu Shi, Zongliang Fu, Shuo Chen, Bohan Zhao, Wei Xu, Changshui Zhang, Jian Li. *Kronos: A Foundation Model for the Language of Financial Markets.* arXiv:2508.02739。

```
@misc{shi2025kronos,
      title={Kronos: A Foundation Model for the Language of Financial Markets},
      author={Yu Shi and Zongliang Fu and Shuo Chen and Bohan Zhao and Wei Xu and Changshui Zhang and Jian Li},
      year={2025},
      eprint={2508.02739},
      archivePrefix={arXiv},
      primaryClass={q-fin.ST},
      url={https://arxiv.org/abs/2508.02739}
}
```
