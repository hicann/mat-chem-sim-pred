<!-- Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the CANN Open Software License Agreement Version 2.0. -->

# SlidingWindowGather

## 1. 算子功能

`SlidingWindowGather` 从输入序列 `x[N, C]`（`float32`）按窗长 `win`、步长 `stride` 与空洞率 `dilation` 提取全部有效滑动窗口，输出窗口张量 `out[P, win, C]`（`float32`）与原序列下标 `index[P, win]`（`int32`），面向振动诊断、负荷预测和时序窗口模型前处理：

- 有效跨度 `span = (win - 1) * dilation + 1`；
- 窗口数 `P = floor((N - span) / stride) + 1`（当 `N < span` 时 `P = 0`，输出空张量且不报错）；
- 第 `p` 窗第 `i` 位置映射到 `n(p, i) = p * stride + i * dilation`，尾部不足一窗的数据直接丢弃，输入中的 `NaN`/`Inf` 按位原样搬运。

## 2. 算法与实现

Host 侧在 `sliding_window_gather_tiling.h` 中执行 64 位整数防溢出校验与分档规划，Device 侧为纯 AIV 核（`KERNEL_TYPE_AIV_ONLY`）：

- **连续线性路径**（`win == stride` 或 `P == 1` 或 `win == 1 && stride == 1`）：大块连续 DMA 搬运叠加 `vadds` 倍增索引生成；
- **2x / 4x 重叠片上复用路径**（`win == 2 * stride` / `win == 4 * stride`）：利用片上 UB 缓存重叠区间，避免全局内存重复读取，宽通道 2x 重叠场景采用 8 槽 × 8 KiB 环形流水；
- **稀疏间隔与紧凑聚集路径**：针对 `stride > win` 的对齐稀疏窗口采用 `vcopy` 压缩，针对小尺寸单通道窗口采用 `vgather` 一次聚集；
- **通用回退路径**：采用 Ascend C `Gather` + `DataCopyPad` 完整覆盖任意 `dilation > 1`、非对齐通道（如 `C = 13`）及大窗口配置。

## 3. 接口与契约

| 参数名 | 方向 | 数据类型 | 形状 | 说明 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | `float32` | `[N, C]` | 长序列输入（`N <= 2^24`, `1 <= C <= 256`, `N * C <= 2^28`） |
| `out` | 输出 | `float32` | `[P, win, C]` | 滑动窗口物化张量（`P <= 10^6`, `P * win * C <= 5 * 10^7`） |
| `index` | 输出 | `int32` | `[P, win]` | 窗口元素在 `x` 中的源下标 |
| `win` | 属性 | `int` | 标量 | 窗口长度，`[1, 8192]` |
| `stride` | 属性 | `int` | 标量 | 窗间步长，`[1, 8192]` |
| `dilation` | 属性 | `int` | 标量 | 窗内空洞率，`[1, 64]` |

## 4. 构建、测试与 OPP 验证

```bash
python3 -m pytest time_series/像是气球一样四处撞/sliding_window_gather/tests/test_sliding_window_gather.py -q
bash build.sh time_series/像是气球一样四处撞/sliding_window_gather --soc=Ascend910B1 --test --ut=auto
bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 \
    --package-out=/tmp/swg_opp time_series/像是气球一样四处撞/sliding_window_gather
bash scripts/verify_opp_package.sh /tmp/swg_opp /tmp/swg_install 0
```

## 5. 验证结果

验证环境：Ascend 910B3（`aarch64`，CANN `9.2.1`，编译目标 `--soc=Ascend910B1`）。

| 检查项 | 命令 | 结果 |
| --- | --- | --- |
| 全仓契约与参考测试 | `python3 -m pytest tests/ut time_series/像是气球一样四处撞/sliding_window_gather/tests -q` | `80 passed, 1 skipped` |
| 常规构建与 CTest | `MATCHEM_REQUIRE_CANN=1 bash build.sh time_series/像是气球一样四处撞/sliding_window_gather --soc=Ascend910B1 --test --ut=auto` | 通过 |
| 直接调用示例（NPU） | `test_aclnn_sliding_window_gather 0` | 通过 |
| OPP 打包 | `bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 ... time_series/像是气球一样四处撞/sliding_window_gather` | 生成 `sliding_window_gather_custom_opp_ubuntu_aarch64.run` |
| OPP 隔离安装与 ACLNN 实机冒烟 | `bash scripts/verify_opp_package.sh <pkg_dir> <install_dir> 0` | `install=passed`，`smoke=passed`（`PASS: all ACLNN output elements match`，覆盖 `dilation > 1`、非对齐 `C=13`、稀疏间隔 `vcopy`、2x/4x 重叠片上复用、宽通道环形流水、连续线性与非法 `dilation` 拒绝） |
