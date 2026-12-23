# DeepONet 双分支前向

用于从函数采样值预测查询点上的场值。**暂缓常规构建**，见[族说明](../README.md)。[Host 接口](op_host/deeponet_host.h) `aclnnDeepOnetForward` 接收 FP32 Branch 输入 `[B,branchDim]`、跨批共享的 Trunk 坐标 `[Q,trunkDim]` 及两组权重；`Q=querySize`。工作区由 `aclnnDeepOnetForwardGetWorkspaceSize` 查询。

[Kernel](op_kernel/deeponet_kernel.h) 分别编码两个输入，对长度为 `latentDim` 的向量求内积，输出 `[B,Q]`。该接口不包含训练或 PDE 残差计算。

从仓库根目录执行。NumPy 测试不调用设备；独立构建仅供排障，未确认 NPU 精度和性能。

```bash
python -m pytest -q pde/deeponet/tests/test_deeponet.py
bash pde/build.sh deeponet  # Linux + CANN
```
