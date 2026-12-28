# BucketPackMask

第二届石油和化工行业人工智能创新大赛（算子赛道）`meow` 队参赛算子内核归档。

## 算子简介

- **算子名称**：`BucketPackMask`（赛题编号 `P3029`）
- **目录归属**：`time_series/meow/bucket_pack_mask/`
- **计算核类型**：`VECTOR`
- **功能描述**：面向变长工业时序序列的分桶紧凑打包与有效掩码生成算子，将不同长度样本按桶规整化封装并输出对应位置编码与掩码。

## 接口与参赛记录

- **终榜提交编号**：`#1740174`（提交 ID：`6b11eef385ad43bbe0ada790`，状态：`Pass`）
- **入口函数**：`extern "C" void run_kernel(...)`
- **说明**：`kernel.asc` 为 CANN 9.0 单文件直调内核实现，参数顺序、数据类型与输出缓冲区约定与赛题官方 `main.asc` 模板一致；文件顶部已按社区规范补充 `CANN Open Software License Agreement Version 2.0` 许可声明。

## 编译与运行

从对应赛题模板获取 `main.asc`、`CMakeLists.txt`、`sample.py`、`reference.py`、`requirements.txt` 与 `run.sh`，将本目录下的 `kernel.asc` 放入工程目录替换同名文件，在已安装 CANN 9.0.0 的 Ascend 910B 环境中执行：

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
bash run.sh npu
```

## 验证结果

- **硬件与软件环境**：Linux `aarch64` / Ascend 910B（`dav-2201`）/ CANN 9.0.0
- **精度与性能验证**：赛题样例及线上全部 15 个公开计分测试点均校验通过（`Pass`）。
