# SgemmFp16Cube

第二届石油和化工行业人工智能创新大赛（算子赛道）`judgeuser_team` 队参赛算子内核归档。

## 算子简介

- **算子名称**：`SgemmFp16Cube`
- **目录归属**：`pde/judgeuser_team/sgemm_fp16_cube/`
- **功能描述**：基于矩阵计算单元执行批量单精度语义矩阵乘 `C = op(A) x op(B)`，支持 `transpose_a`、`transpose_b` 四种转置组合与输入缩放指数属性，在半精度矩阵通道上保证单精度数值精度要求。

## 接口与规格

- **入口函数**：`extern "C" void run_kernel(...)`（CANN 9.0 `npu_kernel_dev` 单文件直调内核 `kernel.asc`）
- **输入**：
  - `A`: `[B, M, K]`（或 `transpose_a=true` 时 `[B, K, M]`），`float32`，ND
  - `B`: `[B, K, N]`（或 `transpose_b=true` 时 `[B, N, K]`），`float32`，ND
- **输出**：
  - `C`: `[B, M, N]`，`float32`，ND
- **属性**：
  - `transpose_a`, `transpose_b`: `bool`
  - `s_a`, `s_b`: 缩放指数参数

## 编译与运行

将本目录下的 `kernel.asc` 放入官方赛题直调工程的 `code/` 目录，在已安装 CANN 9.0 及 Ascend 910B 的环境中执行：

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
bash run.sh npu
```

## 验证记录

- **环境**：Linux `aarch64` / Ascend 910B3（`dav-2201`）/ CANN 9.0.0
- **结果**：样例校验与全部 19 个赛题锁定用例及 8 个扩展压力用例均精度通过。
