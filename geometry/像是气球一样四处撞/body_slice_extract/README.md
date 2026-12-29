<!-- Copyright (c) 2026 Huawei Technologies Co., Ltd. Licensed under the CANN Open Software License Agreement Version 2.0. -->

# BodySliceExtract

## 1. 算子功能

`BodySliceExtract` 实现批量三维体张量带步长切片提取（支持 `float32` / `float16`），面向三维体素、CAD 规则网格及物理场局部子体提取场景。对输入张量 `x[B, D1, D2, D3]` 按逐批次起始坐标 `starts[B, 3]`、切片长度 `sizes[B, 3]` 与步长 `steps[B, 3]` 提取输出 `y[B, S1, S2, S3]`：

- 支持负数起始坐标归一化（`start < 0` 时归一化为 `start + D_a`）；
- 支持正负非零步长（含反向切片）；
- 支持 `pad`（`mode = 0`，越界位置以 `pad_value` 填充，保留 `NaN`/`Inf`/`-0.0` 位模式）与 `crop`（`mode = 1`，仅保留界内有效坐标）两种边界模式。

## 2. 算法与实现

Host 侧按形状、对齐与边界模式进行静态分档，Device 侧为纯 AIV 核（`KERNEL_TYPE_AIV_ONLY`），运行时校验 `starts`/`steps` 并在非单位步长、反向步长或越界时自动回退至通用行 DMA 路径：

- **全量/深度连续块复制路径**：针对 `S2 == D2` 且 `S3 == D3` 的连续体/连续深度切片，采用四阶段 MTE2/MTE3 流水或四槽环形 UB 缓冲流水搬运；
- **32B 对齐三维宽切片路径**：针对 32B 对齐的 `D3`/`S3` 切片，使用面级 `copy_gm_to_ubuf` 与向量 `vcopy` 压缩；
- **多批次单次条带向量压缩路径**：针对 FP32 且 `D3 ∈ {16, 32, 64}` 的紧凑子体，采用单次条带 DMA 与 `vreducev2` 位掩码压缩；
- **小尺寸对齐越界填充路径**：针对 `<= 256 B` 的全越界 FP32 `pad` 切片，直接使用 `vector_dup` 与单次写回；
- **通用行 DMA 回退路径**：完整覆盖任意步长、负步长、非对齐地址、越界填充与 `float16`/`float32` 场景。

## 3. 接口与契约

### 3.1 OPP ACLNN 接口（`msopgen/body_slice_extract_msopgen.json`）

| 参数名 | 方向 | 数据类型 | 形状 | 说明 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | `float32` / `float16` | `[B, D1, D2, D3]` | 批量三维输入体张量（`ND`） |
| `starts` | 输入 | `int32` | `[B, 3]` | 各轴起始坐标（支持负索引） |
| `sizes` | 输入 | `int32` | `[B, 3]` | 各轴目标切片长度（非负） |
| `steps` | 输入 | `int32` | `[B, 3]` | 各轴步长（不可为 0，支持负步长） |
| `y` | 输出 | `float32` / `float16` | `[B, S1, S2, S3]` | 与 `x` 同数据类型的输出子体 |
| `mode` | 属性 | `int` | 标量 | `0` 表示 `pad`，`1` 表示 `crop` |
| `pad_value` | 属性 | `float` | 标量 | `pad` 模式下越界填充值 |

### 3.2 直接调用接口（`op_host/body_slice_extract_host.h`）

常规 CMake 构建提供 `aclnnBodySliceExtractGetWorkspaceSize` 与 `aclnnBodySliceExtract` 裸指针直接调用接口（`mode`: `kBodySliceModePad = 0` / `kBodySliceModeCrop = 1`；`dtype`: `kBodySliceDtypeFloat32 = 0` / `kBodySliceDtypeFloat16 = 1`）。直接调用接口与 OPP 安装包的 ACLNN 张量接口不可混用。

## 4. 构建、测试与 OPP 验证

在仓库根目录执行：

```bash
# 1. Python 独立参考测试（无需 CANN / NPU）
python3 -m pytest geometry/像是气球一样四处撞/body_slice_extract/tests/test_body_slice_extract.py -q

# 2. 常规构建与 CTest（需 CANN）
bash build.sh geometry/像是气球一样四处撞/body_slice_extract --soc=Ascend910B1 --test --ut=auto

# 3. OPP 打包与实机安装 + ACLNN 冒烟验证（需 CANN 与 NPU 设备 0）
bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 \
    --package-out=/tmp/body_slice_extract_opp geometry/像是气球一样四处撞/body_slice_extract
bash scripts/verify_opp_package.sh /tmp/body_slice_extract_opp /tmp/body_slice_extract_install 0
```

## 5. 验证结果

验证环境：Ascend 910B3（`aarch64`，CANN `9.2.1`，编译目标 `--soc=Ascend910B1`）。

| 检查项 | 命令 | 结果 |
| --- | --- | --- |
| 全仓契约与参考测试 | `python3 -m pytest tests/ut geometry/common/test_geometry_opp.py geometry/像是气球一样四处撞/body_slice_extract/tests -q` | `83 passed, 1 skipped` |
| 常规构建与 CTest | `MATCHEM_REQUIRE_CANN=1 bash build.sh geometry/像是气球一样四处撞/body_slice_extract --soc=Ascend910B1 --test --ut=auto` | 通过 |
| 直接调用示例（NPU） | `test_aclnn_body_slice_extract 0` | 通过 |
| OPP 打包 | `bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 ... geometry/像是气球一样四处撞/body_slice_extract` | 生成 `body_slice_extract_custom_opp_ubuntu_aarch64.run` |
| OPP 隔离安装与 ACLNN 实机冒烟 | `bash scripts/verify_opp_package.sh <pkg_dir> <install_dir> 0` | `install=passed`，`smoke=passed`（`PASS: all ACLNN output elements match`，覆盖 FP32/FP16、`crop`/`pad`、负索引、负步长、全量/宽切片/多批次条带压缩及非法参数拒绝） |
