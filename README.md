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
