# BodySliceExtract

第二届石油和化工行业人工智能创新大赛（算子赛道）`judgeuser_team` 队参赛算子内核归档。

## 算子简介

- **算子名称**：`BodySliceExtract`
- **目录归属**：`geometry/judgeuser_team/body_slice_extract/`
- **功能描述**：对三维体数据张量按批量 `starts`、`sizes`、`steps` 执行步进切片提取，支持负起点环绕规范化、正负步长以及 `crop` / `pad` 两种越界处理模式。

## 接口与规格

- **入口函数**：`extern "C" void run_kernel(...)`（CANN 9.0 `npu_kernel_dev` 单文件直调内核 `kernel.asc`）
- **输入**：
  - `x`: `[B, D1, D2, D3]`，`float32` / `float16`，ND
  - `starts`: `[B, 3]`，`int32`，ND
  - `sizes`: `[B, 3]`，`int32`，ND
  - `steps`: `[B, 3]`，`int32`，ND
- **输出**：
  - `y`: `[B, S1, S2, S3]`，与输入 `x` 同 dtype，ND
- **属性**：
  - `mode`: `"crop"` 或 `"pad"`
  - `pad_value`: `float32`

## 编译与运行

将本目录下的 `kernel.asc` 放入官方赛题直调工程的 `code/` 目录，在已安装 CANN 9.0 及 Ascend 910B 的环境中执行：

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
bash run.sh npu
```

## 验证记录

- **环境**：Linux `aarch64` / Ascend 910B3（`dav-2201`）/ CANN 9.0.0
- **结果**：样例校验与全部 15 个赛题锁定用例及 20 个扩展压力用例均位精确通过（0 失配）。
