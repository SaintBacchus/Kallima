# Slice-87 公开 GloVe Twitter 100 输入与穷举真值

本次使用 [Gensim 发布的 GloVe Twitter 100](https://github.com/piskvorky/gensim-data/releases/tag/glove-twitter-100)。[固定版本清单](https://github.com/piskvorky/gensim-data/blob/bd93f51f7536dbf84f194cd8a81c0644b7b95b41/list.json)说明文件由 Stanford GloVe 的 Twitter 27B 词向量转换成 word2vec 文本格式，并将该条目的许可证列为 [PDDL](https://opendatacommons.org/licenses/pddl/)。原模型与数据介绍见 [Stanford GloVe](https://nlp.stanford.edu/projects/glove/)。

官方 VectorDBBench Cohere Medium、ANN Benchmarks 的预制 HDF5 和 Stanford 直链在本轮环境均未能访问。此实验单列为 GloVe 100 维百万级验证，不能代替 Cohere 768 维测试，也没有与 ANN Benchmarks 预制 HDF5 做逐字节比对。

## 输入与切分

| 项目 | 核验结果 |
| --- | --- |
| 压缩文件长度 | 405,932,991 B |
| Gensim 公布的 MD5 | `b04f7bed38756d64cf55b58ce7e97b15` |
| 本次下载 SHA-256 | `0b6c9522eccf92887b280bf2754c8e79cb82cb0c953125a75333dbae49d42288` |
| 原始词表 | 1,193,514 个 UTF-8 词元，100 维 |
| 重复词元、重复 f32 向量、零向量 | 均为 0 |
| 训练集与留出集 | 1,183,514 条与 10,000 条 |
| 测量题 | 留出序号 0–99 用于冷查和同题复查，100–199 用于换题 |

遵循 [ANN Benchmarks 的 GloVe 划分规则](https://github.com/erikbern/ann-benchmarks/blob/2e081ad32c1eccab72dcb739ad886c310b90f715/ann_benchmarks/datasets.py#L190-L225)，保留词表顺序作为原始行号，使用 `np.random.RandomState(1).permutation(1193514)`，将打乱后的前 10,000 行作留出，其余作训练。顺序见 [scikit-learn ShuffleSplit 实现](https://github.com/scikit-learn/scikit-learn/blob/1.5.2/sklearn/model_selection/_split.py#L1859-L1861)。所有行号从 0 开始。

- `train.npy` 和 `test.npy` 以小端 f32 按行存储，十进制经 f64 解析再转为 f32，保留原始模长。可用 `np.load(path, mmap_mode="r", allow_pickle=False)` 按需读取。
- 同名 `.jsonl` 每行是一个 JSON 字符串，内容为原始词元。对应的 `train_index.npy` 和 `test_index.npy` 将分组内行号映射回原始行号。
- 训练 ID 是 `f"g{i:07d}"`，查询 ID 是 `f"q{i:05d}"`，其中 i 为各自分组内的行号。只向索引写入训练集。遇到重复词、重复 f32 向量、非有限值或零向量会终止验证。
- `input.json` 记录文件指纹和参数。`duplicates.json` 按原始行号记录异常。

## 真值

每个分块最多 8,192 行。在 f32 下按行计算平方和及平方根，分别对问题和训练向量做 L2 归一化并计算点积。穷举全部符合条件的候选，保留最高 10 条。同分按训练 ID 升序。额外将同一输入转为 f64 重算归一化和所有点积，200 题 × 3 个可见范围的有序 ID 均一致。

| 可见范围 | 训练行 i 的选择条件 | 候选数 |
| --- | --- | ---: |
| 100% | 全部训练行 | 1,183,514 |
| 20% | `i % 10 < 2` | 236,704 |
| 1% | `i % 100 == 0` | 11,836 |

`oracle.jsonl` 每行包含题号、查询 ID 和三组真值。文件 SHA-256 为 `8c298e0770e0216b43e7f4c6ed855bcd716dae94e959b9221480ac35295ae0e8`。`oracle_main.jsonl` 和 `oracle_switch.jsonl` 按题组拆分，`oracle_100.jsonl`、`oracle_20.jsonl` 和 `oracle_1.jsonl` 按过滤条件拆分。`oracle_f64.jsonl` 用于交叉核验。`oracle.json` 包含评分口径和输出摘要。平台或 BLAS 版本不同可能导致浮点末位差异。

## 重建与复核

使用 Python 3.12 和 NumPy 2.5.5。在脚本目录执行，选择全新的输入目录以避免覆盖旧结果。

```sh
mkdir glove-data
curl --fail --location --output glove-data/glove-twitter-100.gz \
  https://github.com/piskvorky/gensim-data/releases/download/glove-twitter-100/glove-twitter-100.gz
python3 -B prepare_glove.py glove-data
python3 -B exact_glove.py glove-data
```

离线汇总使用 Python 3.10 及以上标准库，需要 `oracle.jsonl`、每种布局的 `layout.json`、逐题 SDK 结果和对应的 `.json.gz` 请求记录。若同时提供 `oracle.json` 则会核对文件校验和，且始终验证全部真值的有序 ID 摘要。

```sh
python3 -B verify_glove.py --root RUN_DIRECTORY --glove glove-data
```

检验每次调用对应的请求记录摘要、请求及字节计数、20 ms 等待、索引摘要及跨轮次排序与得分。从 `single/results` 和 `auto/results` 各读取 3 轮。每轮无过滤 100 题，两个过滤组均为 0、11、…、99 共 10 题。每题冷查、同题热查和换题各一次。窗口内都比较同一题的冷热排序和分数，命中真值的余弦分数绝对误差上限为 0.00003。缺少原始向量时，只能检查真值外结果的分数不高于第十名加容差，无法逐项重算它们的精排分数。

`slice87_queries.csv` 包含 2,160 条阶段记录。`slice87.csv` 以轮次、布局、过滤与阶段分组，耗时分位采用最近秩，RSS 取组内最大值，其余数值取逐题平均。开库耗时只在冷查行列出。`slice87_paired.csv` 按相同轮次、可见范围与阶段配对，召回差值为 auto 减 single 的百分点，其余变化率为相对 single 的百分比，分母为零时留空。过滤组每轮只有 10 题，P95 和 P99 均为该组最大值。

## Slice-91 扩探对照

同一输入的主对照交替使用 `low_dim_ivf_probe_multiplier=1` 和 `4`，另有单段倍率 1 与 8 的补测。该配置适用于低维 2 位 IVF，默认为 1。检查脚本和 `verify_glove.py` 放在同一目录。使用 Slice-91 的原始包，在解压目录运行下列命令。

```sh
python3 -B harness/verify_expansion.py --root formal --glove glove --previous previous
python3 -B harness/verify_single.py --root diagnostic --glove glove --reference formal
```

主对照的 `formal/1` 与 `formal/4` 各自包含两种布局，`previous` 是 Slice-87 的三轮记录。`diagnostic/1` 与 `diagnostic/8` 只含单段。主实验及补测均每组独立测三轮。配对表汇总逐轮中位，变化率取同轮变化率的中位。主实验的旧版对照核验实际读取的对象键、非 LIST 区间与字节，不要求重传后生成的 LIST 压缩长度相同。倍率只改变无过滤查询的探测预算，两个过滤组的排序、分数、请求和响应体字节应逐题匹配。

脚本读取 SDK 和 HTTP 记录，在线采集时另用原始 f32 矩阵重算所有命中分数。单段补测是在看到主实验的准确率之后增加，重复使用同一 200 题，不能用作独立验证集。
