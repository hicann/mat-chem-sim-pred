# PINN 全连接前向与输入梯度

用于从坐标预测物理场。**暂缓常规构建**，见[族说明](../README.md)。[Host 接口](op_host/pinn_host.h) `aclnnPinnFC` 接收 FP32 坐标 `[B,inputDim]`、打包权重与偏置，输出场值 `[B,outputDim]` 和一阶导数缓冲区 `[B,outputDim,inputDim]`。工作区大小由 `aclnnPinnFCGetWorkspaceSize` 查询。

[Kernel](op_kernel/pinn_kernel.h) 手动计算反向传播，不计算完整的 PDE 损失。`WriteGradients` 向每个输入维度写入同一个 `grad[0]`，因此无法区分不同坐标方向的偏导数。

从仓库根目录执行。NumPy 测试不调用设备；独立构建仅供排障，未确认 NPU 精度和性能。

```bash
python -m pytest -q pde/pinn/tests/test_pinn.py
bash pde/build.sh pinn  # Linux + CANN
```
