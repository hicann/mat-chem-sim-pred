# SphericalHarmonicsYlm

第二届石油和化工行业人工智能创新大赛（算子赛道）`meow` 队参赛算子内核归档。

## 算子简介

- **算子名称**：`SphericalHarmonicsYlm`（赛题编号 `P3021`）
- **目录归属**：`md/meow/spherical_harmonics_ylm/`
- **计算核类型**：`VECTOR`
- **功能描述**：面向三维方向向量的实球谐函数（Real Spherical Harmonics Y_lm）批量求值算子，支持高阶角动量分量的向量化递推计算。

## 接口与参赛记录

- **终榜提交编号**：`#1832904`（提交 ID：`6b16fd6885ad43bbe02c1911`，状态：`Pass`）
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
