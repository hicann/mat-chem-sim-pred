# FNO 一维谱变换前向

用于规则网格上的场映射。**暂缓常规构建**，见[族说明](../README.md)。[Host 接口](op_host/fno_host.h) `aclnnFNOForward` 接收 FP32 网格数据和升维、谱变换、投影参数；工作区由 `aclnnFNOForwardGetWorkspaceSize` 查询。

[NumPy 测试](tests/test_fno.py) 使用 `[B,gridDim,inChannels] → [B,gridDim,outChannels]`。设备端显式计算一维 DFT/IDFT，不调用通用 FFT。[Kernel](op_kernel/fno_kernel.h) 中的 `ProjectToGlobal` 只按输出通道写值，未遍历所有网格点。设备输出的布局和覆盖范围仍需与 NumPy 结果核对。

从仓库根目录执行。NumPy 测试不调用设备；独立构建仅供排障，未确认 NPU 精度和性能。

```bash
python -m pytest -q pde/fno/tests/test_fno.py
bash pde/build.sh fno  # Linux + CANN
```
