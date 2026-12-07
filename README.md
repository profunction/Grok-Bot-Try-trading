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

## 多模型对比（同一协议，120 个测试窗）

除了 Kronos-small，这次还放上了能在 CPU 上真正跑起来的模型，用同一个向前滚动协议打分。Moirai 没有数字，原因写在下面，没有用任何填充结果代替。

参加比较的模型：

| 名称 | 是什么 |
| --- | --- |
| `kronos-small` / `kronos-base` | Kronos 24.7M 和 102.3M，各抽 1 条路径（`sample_count=1`） |
| `chronos-bolt-small` / `chronos-bolt-base` | Amazon Chronos-Bolt，点预测用 0.5 分位 |
| `timesfm` | Google TimesFM 2.5（200M）。2.0 的 500M 在 CPU 上要大约 16 GB 内存，没有用。包里的 TimesFM 3 类依赖另外的 `timesfm3`，这次环境没有装上 |
| `flat` | 收盘价不变，也就是基线本身 |
| `momentum` | 把最近约 24 根的平均收益率往后重复 |
| `meanrev` | 从最后收盘价走回窗口均值 |
| `ets` | 每个窗口单独拟合 Holt 线性指数平滑，拟合时看不到该窗口的未来 |
| `moirai` | **跳过。** `uni2ts` 要求 `torch<2.5` 并会拉 CUDA 版 PyTorch，会换掉这里的 CPU 版 torch，Chronos-Bolt 又需要 `torch>=2.7`。没有跑，也没有编造结果 |

命令：

```bash
python -m kronos_analysis compare \
  --symbols BTC/USDT,SOL/USDT --timeframes 1h,4h,1d \
  --windows 120 --val-windows 40 --lookback 256 --pred-len 6 --stride 6
```

协议：每个品种、每个周期各 1216 根已收盘 K 线。最早的 40 个窗口只用来拟合集成权重，后面 120 个不重叠窗口才是成绩。步长等于预测长度 6，所以 1 小时线看 6 小时，4 小时线看 24 小时，日线看 6 天。权重是验证集上期末收盘价的非负最小二乘，加起来等于 1，测试段的真实价格不参与拟合。`flat` 单独记分，不进集成。集成有四种：中位数、平均数、加权、方向投票。投票只有方向，没有价格误差。

交易指标：每个窗口若预测上涨就做多、下跌就做空，持有到预测期末再平仓。手续费按每笔往返 8 个基点（0.08%）从名义本金里扣；`cumulative_return_gross` 是扣费前的复利。方向检验是双侧二项检验，零假设是「非平仓信号里方向猜对的概率等于 50%」。`distinguishable_from_50pct` 还要求至少 30 次出手且 p < 0.05。这 72 次检验没有做多重比较校正。它也不等于「胜过一直看涨」或「胜过价格不动」。

行情源仍是 `binance:data-api.binance.vision`。整次比较大约 13 分钟（CPU）。

**价格误差：没有谁稳定地胜过「收盘价不变」。** 六组里，期末 MAE skill 为正的只有 SOL/USDT 1 小时这一组，而且很小：TimesFM +0.002，集成中位数 +0.013，集成平均 +0.018。其余所有模型、其余所有周期，skill 都是负的。Kronos-base 在六组里的价格 skill 都比 Kronos-small 更差。加权集成用的是更早的 40 窗，出了验证集就不灵：SOL 1 小时上它把约 63% 的权重给了 Kronos-base，测试 skill 是 -0.101，反而不如不加权的中位数。

方向准确率大多在 40% 到 58% 之间。72 个检验里，未校正时只有 1 个和 50% 有统计差别：TimesFM 在 BTC/USDT 日线上的准确率是 39.2%（p = 0.022），这是**显著地更差**，不是更好。没有任何一个模型显著地好于 50%。按 72 次检验做 Bonferroni（大约 0.0007）之后，一个都不显著。

下面每格是「方向准确率 / 期末 skill」。投票没有 skill。

| 模型 | BTC 1h | BTC 4h | BTC 1d | SOL 1h | SOL 4h | SOL 1d |
| --- | --- | --- | --- | --- | --- | --- |
| kronos-small | 53.3% / -0.263 | 44.2% / -0.649 | 58.3% / -0.683 | 57.5% / -0.171 | 49.2% / -0.692 | 56.7% / -0.629 |
| kronos-base | 55.8% / -0.289 | 50.0% / -0.662 | 50.0% / -1.453 | 51.7% / -0.207 | 54.2% / -0.458 | 49.2% / -1.311 |
| chronos-bolt-small | 47.5% / -0.051 | 50.8% / -0.046 | 49.2% / -0.059 | 52.5% / -0.028 | 49.2% / -0.045 | 50.0% / -0.100 |
| chronos-bolt-base | 51.7% / -0.111 | 49.2% / -0.047 | 41.7% / -0.075 | 54.2% / -0.045 | 46.7% / -0.043 | 46.7% / -0.055 |
| timesfm | 43.3% / -0.222 | 44.2% / -0.082 | 39.2% / -0.048 | 52.5% / +0.002 | 45.0% / -0.101 | 45.8% / -0.029 |
| momentum | 53.3% / -0.088 | 50.8% / -0.135 | 53.3% / -0.110 | 47.5% / -0.163 | 52.5% / -0.113 | 54.2% / -0.114 |
| meanrev | 47.5% / -1.256 | 49.2% / -1.216 | 49.2% / -1.039 | 50.0% / -1.003 | 54.2% / -1.116 | 48.3% / -1.031 |
| ets | 51.7% / -0.065 | 49.2% / -0.062 | 50.0% / -0.019 | 50.8% / -0.039 | 49.2% / -0.035 | 47.5% / -0.015 |
| 集成中位数 | 54.2% / -0.011 | 50.0% / -0.033 | 45.8% / -0.007 | 57.5% / +0.013 | 47.5% / -0.023 | 50.0% / -0.012 |
| 集成平均 | 50.0% / -0.051 | 45.8% / -0.123 | 47.5% / -0.078 | 56.7% / +0.018 | 45.8% / -0.079 | 47.5% / -0.121 |
| 集成加权 | 50.0% / -0.051 | 47.5% / -0.088 | 53.3% / -0.021 | 49.2% / -0.101 | 44.2% / -0.078 | 47.5% / -0.049 |
| 方向投票 | 38.3% | 36.7% | 31.7% | 44.2% | 35.0% | 32.5% |

交易盈亏不能当成「模型赢了」。这六段测试里买入持有的复利都是负的（大约 -38%、-27%、-56%、-32%、-19%、-72%）。价格在跌的时候，经常做空的规则即使价格预测比「不动」更差，复利也可能是正的。例如 SOL 日线上 Kronos-small 的净复利大约 +151%，但期末 skill 是 -0.629，方向 p 值 0.17，不是可复现的优势。扣掉 8 个基点之后，多数模型和集成的净复利仍是负的。

![六组行情上的 skill 和方向准确率](examples/model_comparison.png)

完整数字在 `examples/model_comparison.json`。单次预测也可以指定模型，JSON 里会带每个模型和集成的方向：

```bash
python -m kronos_analysis predict --symbol BTC/USDT --timeframe 1h --pred-len 6 \
  --models kronos-small,chronos-bolt-small,timesfm,ets
```

## 测试

```bash
pytest
```

测试覆盖时间戳、行情解析（含 KuCoin 那套 open/close/high/low 列顺序）、置信度和 MAE/MAPE/skill、K 线合法性、CLI 参数，以及 vendored Kronos 能导入、`predict_paths` 存在。测试不下载权重，也不访问网络。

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
