# EdgeIndexCoalesce

第二届石油和化工行业人工智能创新大赛（算子赛道）`judgeuser_team` 队参赛算子内核归档。

## 算子简介

- **算子名称**：`EdgeIndexCoalesce`
- **目录归属**：`graph/judgeuser_team/edge_index_coalesce/`
- **功能描述**：对图结构边列表 `(src, dst)` 进行字典序去重合并，对重复边的属性张量执行求和归约，并输出去重后的边索引、归约后边属性以及原边到去重边的逆映射 `inverse`。

## 接口与规格

- **入口函数**：`extern "C" void run_kernel(...)`（CANN 9.0 `npu_kernel_dev` 单文件直调内核 `kernel.asc`）
- **输入**：
  - `edge_index` / `src`, `dst`: 图边端点索引，`int32` / `int64`，ND
  - `edge_attr`: 可选边属性张量，`float32`，ND
- **输出**：
  - `out_edge_index`: 去重并排序后的边索引
  - `out_attr`: 归约合并后的边属性
  - `inverse`: 原始边到输出边的映射下标

## 编译与运行

将本目录下的 `kernel.asc` 放入官方赛题直调工程的 `code/` 目录，在已安装 CANN 9.0 及 Ascend 910B 的环境中执行：

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
bash run.sh npu
```

## 验证记录

- **环境**：Linux `aarch64` / Ascend 910B3（`dav-2201`）/ CANN 9.0.0
- **结果**：样例校验与全部 49 个赛题锁定及扩展压力用例（含越界保护校验）均通过。
