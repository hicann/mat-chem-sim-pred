# BucketPackMask

第二届石油和化工行业人工智能创新大赛（算子赛道）`judgeuser_team` 队参赛算子内核归档。

## 算子简介

- **算子名称**：`BucketPackMask`
- **目录归属**：`time_series/judgeuser_team/bucket_pack_mask/`
- **功能描述**：按序列长度与桶边界将变长时序批次打包到对应桶张量，并输出有效位掩码 `mask`、样本逆映射 `inverse` 与各桶容量 `caps`。

## 接口与规格

- **入口函数**：`extern "C" void run_kernel(...)`（CANN 9.0 `npu_kernel_dev` 单文件直调内核 `kernel.asc`）
- **输入**：
  - `x`: 打包输入特征张量，`float32` / `float16`，ND
  - `offsets`: `[B + 1]`，`int32`，ND（变长序列偏移）
  - `bounds`: `[K]`，`int32`，ND（升序桶上界）
- **输出**：
  - `packed`: 按桶对齐打包后的输出张量，与输入 `x` 同 dtype
  - `mask`: 打包位置有效掩码，`int8` / `bool`
  - `inverse`: 样本在打包张量中的定位映射，`int32`
  - `caps`: 各桶实际容量统计，`int32`

## 编译与运行

将本目录下的 `kernel.asc` 放入官方赛题直调工程的 `code/` 目录，在已安装 CANN 9.0 及 Ascend 910B 的环境中执行：

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
bash run.sh npu
```

## 验证记录

- **环境**：Linux `aarch64` / Ascend 910B3（`dav-2201`）/ CANN 9.0.0
- **结果**：样例校验与全部 15 个赛题锁定用例及 10 个扩展压力用例均位精确通过（0 失配）。
