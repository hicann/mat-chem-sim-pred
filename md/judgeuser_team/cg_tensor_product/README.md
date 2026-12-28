# CGTensorProduct

第二届石油和化工行业人工智能创新大赛（算子赛道）`judgeuser_team` 队参赛算子内核归档。

## 算子简介

- **算子名称**：`CGTensorProduct`
- **目录归属**：`md/judgeuser_team/cg_tensor_product/`
- **功能描述**：根据耦合路径列表 `path` 与 Clebsch-Gordan 系数，对两个不可约表示张量 `a`、`b` 与权重 `W` 执行等变张量积收缩计算。

## 接口与规格

- **入口函数**：`extern "C" void run_kernel(...)`（CANN 9.0 `npu_kernel_dev` 单文件直调内核 `kernel.asc`）
- **输入**：
  - `a`: `[B, ..., 2*l1 + 1]`，`float32`，ND
  - `b`: `[B, ..., 2*l2 + 1]`，`float32`，ND
  - `W`: 路径权重张量，`float32`，ND
  - `path`: 耦合路径规格，`int32`，ND
- **输出**：
  - `out`: 张量积收缩结果，`float32`，ND
- **属性**：
  - `l1`, `l2`: 输入不可约表示阶数

## 编译与运行

将本目录下的 `kernel.asc` 放入官方赛题直调工程的 `code/` 目录，在已安装 CANN 9.0 及 Ascend 910B 的环境中执行：

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
bash run.sh npu
```

## 验证记录

- **环境**：Linux `aarch64` / Ascend 910B3（`dav-2201`）/ CANN 9.0.0
- **结果**：样例校验与全部 15 个赛题锁定用例均精度通过。
