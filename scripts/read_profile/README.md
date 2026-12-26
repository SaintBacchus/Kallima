# 千万条只读归因

使用 Slice-88 已验证的只读夹具、100 个不可变 KSG2、32 维 f32 矩阵和原到达表前四题。对照只改变 Release SDK。每个场景新建两个进程、两个空 SDK 缓存和独立中继，两个版本同时运行。操作系统页缓存保留。每个进程串行执行，逐题立即重复。

- sequence 依次执行带向量的 get、BM25、向量和混合查询。只有第一条是独立冷查。前三次访问可能决定后续读者的加载方式。
- bm25、vector、hybrid 各自从空缓存启动，题目与 sequence 相应位置完全相同。使用强一致和 settings.json 原预算，不开后台任务。
- 每个操作保留单调时钟调用窗口，按区间交集拆分来自同一物理 Range 的响应。并发重叠仅合并中继时间，重试和重复响应照实计费。统计中继从收到请求至取得上游响应的耗时，含每请求附加的 20 ms。该值与引擎阶段可能重叠。
- 进程高水位由 Linux VmHWM 给出，随进程累积。另列调用前后 RSS、引擎记账、缓存文件逻辑长度和分配块字节。get 无独立查询 Profile。旧 SDK 的剩余时间包含准备，新 SDK 的剩余时间排除了准备。每种操作只有一对诊断样本，不推断分位数或吞吐增益。

## 重算

使用 Python 3.12，在仓库根运行。参数依次为测量目录、该次控制对象布局和不可变段条目映射。核对实验档案中的校验和后再重算。

```sh
python3 -B -m unittest scripts.read_profile.test_attribution
python3 -B scripts/read_profile/verify.py "$RUN/formal" "$RUN/layout.json" "$RUN/entry-map.json"
```

重跑需要在本机配置归档中的 relay88.py、fork88.py 和 map92.py，按 Slice-88 夹具说明设置两个隔离的 MinIO 实例及 FT_USER、FT_SECRET_FILE。前者只读别名校验不可变段 ETag，后者保存本次空增量视图。先在计时之外校验对象、矩阵及目录并生成 entry-map.json，将中继目录和 boto3 放在 PYTHONPATH 中。两个解压 SDK 目录均直接包含 kallima 包。保留充足临时磁盘，进程退出即回收各自的临时缓存。

```sh
cp "$(python3 -B "$FIXTURE/fork88.py")" "$RUN/layout.json"
python3 -B scripts/read_profile/run.py --before "$BASE_SDK" --after "$NEW_SDK" \
  --fixture "$FIXTURE" --layout "$RUN/layout.json" --settings scripts/read_profile/settings.json \
  --cache "$CACHE_PARENT" --out "$RUN/formal"
cp "$FIXTURE/entry-map.json" "$RUN/entry-map.json"
```

## Slice-93 点读复核

沿用同一套千万条只读对象和 settings.json。预先从公共分片 0、99 和已核对摘要的 f32 输入矩阵生成独立答案，记录每条正文的 UTF-8 SHA-256 与向量原始字节。测量时按旧新、新旧、旧新顺序串行运行三轮。两个版本各自新建进程和缓存，每次请求都在同一进程立即复查一次。get 没有排名查询的每题限额参数。

- 两种投影各从首条切换到末条，另从缺失切换到含 11 个 ID 的跨段批次，含重复、空缺、不连续行、页边界和短尾页。带向量的首末组还用保留的磁盘缓存重开进程读首条。换题不视为独立冷启。
- 逐次核对 ID、顺序、正文摘要、向量字节和强读 LIST。按 HTTP 实际区间与 KSEG 目录的交集验证正文覆盖的页和向量涉及的段。报告进程累计高水位与调用返回后的磁盘采样，后者不包含下载暂存峰值。
- 原始档案内 formal/PROTOCOL.md 和 point.py 给出生成答案和重跑方法。以下命令仅需标准库，可从原始档案重算逐次表。试验必须保留未通过的候选记录，按各自的程序摘要分别复核。

```sh
python3 -B scripts/read_profile/verify_points.py 93 "$RUN/formal" | cmp - "$RUN/formal.csv"
python3 -B scripts/read_profile/verify_points.py 93 "$RUN/formal" --compat | cmp - "$RUN/compat/compat.csv"
```

## Slice-94 无损向量行

沿用上述配对和两个诊断视图，阶段参数改为 94。另加三轮新版逐个调用的控制组，使用同样的两次缺失读取暖机，然后依原序单独强读 11 个 ID 并重复。重算时检查目标 f32 字节、区间并集、相邻合并、请求总数与 Range 数。KDVC 头、槽号和实际向量分别计费。

```sh
python3 -B scripts/read_profile/verify_points.py 94 "$RUN/formal" | cmp - "$RUN/formal.csv"
python3 -B scripts/read_profile/verify_points.py 94 "$RUN/formal" --compat | cmp - "$RUN/compat/compat.csv"
```

## Slice-95 本地已有 KDVC 时打开 ANN

准备阶段从只读段逐列提取 100 个原始 KDVC，与输入矩阵逐字节比对。每个进程以相同的本地列文件开始，不预放 KCOL、目录和索引。此状态已有 1,320,002,000 B，超过配置的 512 MiB。它复现已有缓存的升级行为，不能验证磁盘配额。初始化传输不计入查询。三轮串行交替，保留相同的 20 ms、强读及各项搜索参数。

- pv 从首条点读切换到向量，再切回点读，随后保留磁盘重开。ph 独立从点读切换到混合。每个操作立即复查，实际冷热以 Profile 为准。
- 按段累积所有物理范围，检查是否覆盖完整索引。对照有序结果、正文摘要、分数、候选数和精排数。另以输入矩阵复算返回行的余弦。SDK 不暴露精排前全部候选 ID，另由引擎测试直接比较过滤候选。
- 完整运行参数见档案 formal/PROTOCOL.md。对照必须始于同一组物理段，不得给其中一臂预放分区。离线重算使用下列命令。

```sh
python3 -B scripts/read_profile/verify_ann.py "$RUN/formal" | cmp - "$RUN/formal.csv"
python3 -B scripts/read_profile/verify_ann.py "$RUN/pilot" --pilot | cmp - "$RUN/pilot.csv"
```

## Slice-96 内存与传输

沿用 settings.json、Slice-92 物理段和前四题。三轮新旧 SDK 使用各自的进程、中继和空缓存，同机并发，轮流先启动。每臂按固定顺序连续点读、BM25、向量、混合，每题立即重复一次。单列搜索返回的 cache_status，只有第一题的首次访问从全空状态开始。完整重跑和采样细节见归档 formal/PROTOCOL.md。

- 每题核对请求、响应字节与方法、物理范围、点读原始行、全文摘要、排序及分数、候选和精排数。用输入矩阵全扫描得到固定向量题的真值。离线核验使用归档中的真值行与余弦。
- 约每 50 ms 采样一次进程与内存计数，额外记录操作边界。进程 VmHWM 与各池峰值是累积值，不能将各池峰值相加。采样最大 RSS 对应时刻的差额包含未驻留和估算误差。短暂峰值可能漏采，3.5 GiB 门槛按各进程 VmHWM 最坏值核对。
- 计时后分别检查 1 B 查询限额拒绝、同实例两路恢复强读及卸载后的余额。附加诊断请求不计入正式查询。默认复核逐题列出物理计划差异，附加 --strict-plan 可拒绝任何变化。

```sh
python3 -B scripts/read_profile/verify_memory.py "$RUN/formal" | cmp - "$RUN/formal.csv"
python3 -B "$RUN/formal/summary96.py" "$RUN/formal.csv" | cmp - "$RUN/medians.csv"
```

## Slice-97 磁盘配额与重开

使用与 Slice-96 相同的只读根和前两题。准备阶段校验 36 份真实 KDVC，每个缓存根预置 24 份冷空间存量和 12 份模拟中断的暂存。两版均从同样的文件与空内存缓存启动。每轮先点读与 BM25，各重复一次，进程直接退出后从原目录再测。三轮共 12 个进程、48 次调用。复现说明见归档 formal/PROTOCOL.md。

- 同时核对缓存根、文件身份、逻辑与分配字节、引擎预留与回收以及每次请求的响应和内容。512 MiB 与 640 MiB 的验收以正式文件与含暂存的逻辑字节为准，同时报告实际块分配、扫描间隔与引擎峰值。
- 在解压目录中运行 `python3 -B formal/read_profile/verify_disk.py formal | cmp - formal.csv`。诊断超限原因可加 `--diagnose`，放行时不使用该参数。实时目录遍历无法证明瞬时不超限，须结合写入前的预留与并发、失败、取消和崩溃重开测试。

## Slice-98 流式压实和重开

复用同一批 100 个只读 KSEG，按原始顺序取前 2、10、100 个。每段 10 万行，ID 在各段之间交错。每个版本使用独立的空缓存和临时 MinIO 写入目的地。每个请求由中继附加 20 ms 延迟，包含分片上传和根提交。两版固定每批 10 万行和 128 MiB 输入预算。

- 解压归档后，在仓库根执行 `python3 -B scripts/read_profile/verify_compaction.py "$RUN/formal" | cmp - "$RUN/formal.csv"`。检查原始根、行序和词项摘要、全局统计、SDK 与中继计数、Range 边界、上传和发布顺序、内存和磁盘峰值、独立重开。使用 `--diagnose` 可检查先导数据，不能用于正式放行。
- 在解压目录用 `python3 -B report.py --replay .` 复核归档哈希、跨版本输入、发布前后读写和独立崩溃场。阶段汇总用相同输入规模的三轮中位数和资源最高值。若旧版达到磁盘上限，列出截至拒绝时的开销，不折算完成吞吐或加速比。
- 压实耗时不含准备输入、逐行检查和重开。独立 Rust 程序使用 Tantivy 读取每个分裂的实际倒排，连同正文、向量槽位和原始 f32 逐行验证。离线重算读取保留的摘要和 HTTP、进程日志。重新解析正文和倒排需要在保留原输入和输出对象时运行随附的驱动。

### Slice-99 向量导航与请求差分

从[远端实测](../../docs/REMOTE_RESULTS.md#slice-99)核对 `Kallima-Slice-99-MinIO.zip` 的 SHA-256。用 Python 3.11 或更高版本直接读取压缩包，无需额外依赖。

```bash
python3 -B scripts/read_profile/verify_navigation.py /workspace/Kallima-Slice-99-MinIO.zip
```

`verify_navigation.py` 从发布根、KRBQ 头和段入口重建被替换的五个目录区间与 KNAV 区间。每对阶段核对返回的 ID、分数、探测、候选和精排数量，再按对象、方法、Range 头和实收字节构造请求多重集，保留重复发送次数，允许并发到达顺序不同。仅五段冷查允许这六个区间产生差异。同题复查必须只有一个 LIST。`--pilot` 只检查先导样本。

归档内另有 `report.py --replay`、采样驱动、离线 Rust 观测补丁和构建证明，详见包内 README。解压后在归档根执行 `sha256sum --quiet -c SHA256SUMS` 和 `python3 -B report.py --replay`，从轨迹及真值重算汇总。压缩包不含 MinIO 数据、完整索引、SDK 或密钥。重建索引会改变对象标识，需重复镜像和逐对象校验。
