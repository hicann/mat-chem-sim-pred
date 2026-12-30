# QuantScaleCalib

第二届石油和化工行业人工智能创新大赛（算子赛道）`Neon出战` 队参赛算子内核归档。

## 算子简介

- **赛题信息**：[第二届石油和化工行业人工智能创新大赛 · 算子赛道](https://cannjudge.cn/public/mat-chem-sim-pred) · 第 09 题 · `P3036`
- **算子名称**：`QuantScaleCalib`
- **目录归属**：`time_series/Neon出战/quant_scale_calib/`
- **计算核类型**：`VECTOR`
- **功能描述**：面向对称/非对称与分位数标定的通道量化参数校准算子，按通道过滤 NaN 后完成极值或精确分位数统计，输出 `scale`、整数零点与饱和舍入后的 `int8` 量化编码。

## 参赛记录与接口

- **终榜提交**：[#1839389](https://cannjudge.cn/public/mat-chem-sim-pred/quantscalecalib/submission/6b1784e585ad43bbe0db0757)（状态：`Pass`，单项得分 `57.99`，单项排名 `#25`）
- **原提交源码 SHA-256**：`fe86badd5c0b5f11a5ed189e32a1a37a8770b84edff7a6deefddac0b9d001b03`
- **入口函数**：`extern "C" void run_kernel(...)`
- **实现说明**：`kernel.asc` 为 CANN 9.0 单文件直调 Ascend C 内核实现，参数顺序、数据类型与输出缓冲区约定与对应赛题官方 `main.asc` 模板保持一致。文件顶部已按社区规范补充 `CANN Open Software License Agreement Version 2.0` 许可声明。

## 编译与运行

从对应赛题 CANNJudge 模板获取 `main.asc`、`CMakeLists.txt`、`sample.py`、`reference.py`、`requirements.txt` 与 `run.sh`，将本目录下的 `kernel.asc` 放入模板根目录替换同名文件。在已加载 CANN 9.0.0 环境的 Ascend 910B 设备上执行：

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
python3 -m pip install -r requirements.txt
bash run.sh npu
```

## 验证说明

- **线上复测环境**：Linux `aarch64` / Ascend 910B（`dav-2201`）/ CANN 9.0.0
- **线上验证结果**：该题全部 19/19 个公开计分测试点均校验通过（`Pass`），并已通过赛后代码复核计入终榜。本次赛后归档仅作社区许可头补充与静态格式检查，未在本地重新上板。
