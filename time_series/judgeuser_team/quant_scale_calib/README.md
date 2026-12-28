# QuantScaleCalib

第二届石油和化工行业人工智能创新大赛（算子赛道）`judgeuser_team` 队参赛算子内核归档。

## 算子简介

- **算子名称**：`QuantScaleCalib`
- **目录归属**：`time_series/judgeuser_team/quant_scale_calib/`
- **功能描述**：对输入特征张量按指定校准模式（对称 / 非对称 / 分位数等）计算逐通道量化参数 `scale`、`zp`，并输出对应的定点量化结果 `q`。

## 接口与规格

- **入口函数**：`extern "C" void run_kernel(...)`（CANN 9.0 `npu_kernel_dev` 单文件直调内核 `kernel.asc`）
- **输入**：
  - `x`: 待校准输入张量，`float32` / `float16`，ND
- **输出**：
  - `scale`: 量化缩放因子，`float32`，ND
  - `zp`: 量化零点，`int32`，ND
  - `q`: 量化输出张量，`int8` / `int32`，ND

## 编译与运行

将本目录下的 `kernel.asc` 放入官方赛题直调工程的 `code/` 目录，在已安装 CANN 9.0 及 Ascend 910B 的环境中执行：

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
bash run.sh npu
```

## 验证记录

- **环境**：Linux `aarch64` / Ascend 910B3（`dav-2201`）/ CANN 9.0.0
- **结果**：样例校验与全部 19 个赛题锁定用例及 25 个扩展压力用例均精度通过。
