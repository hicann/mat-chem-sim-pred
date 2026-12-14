# `deepmd_radial_env_descriptor_fused` 设计说明

## 1. 实际计算语义

本算子是单输入维度上的逐元素融合算子，对 `rel_coord`、`radial_weight`、`env_scale` 的每个元素独立计算：

```text
out[i] = rel_coord[i] + env_scale[i] * exp(rel_coord[i] * radial_weight[i] / nbr_count)
```

实现中把 `1 / nbr_count` 预先算成 `scaleFactor`，Kernel 内依次执行 `Mul → Muls → Exp → Mul → Add`。该实现不包含 DeepMD SeA 的光滑余弦截断、径向基函数、角向项或邻居归约。

## 2. Kernel 分核与 tiling

- 输入按一维展平后的 `totalLength` 处理，tiling 数据只包含 `totalLength`、`attrParam`（即 `nbr_count`）和 `tileNum`。
- 每个 AI Core 分到 `avgLen = ceil(totalLength / blockNum)`，再向上对齐到 `TILE_LENGTH = 1024`；最后一个 Core 只处理剩余长度，空 Core 直接返回。
- 每个 Core 内部按 `TILE_LENGTH` 分块循环，使用 `BUFFER_NUM = 2` 的输入/输出队列实现双缓冲。
- 三个输入和输出均为 FP32 ND，输出 shape 由 InferShape 直接复用 `rel_coord` 的 shape。

## 3. Host 侧校验

`op_host/deepmd_radial_env_descriptor_fused_host.cpp` 与算子原型负责：

- **算子原型**（`op_def.cpp`）把三个输入和输出限定为 `DT_FLOAT`、`FORMAT_ND`；
- **Tiling 校验**（`ValidateShapes`）检查三个输入 shape 指针非空、维数一致、每一维大于 0 且三个输入逐维相同，并把一维元素总数限制在 `uint32` 范围内；
- **属性处理**：读取 `nbr_count` 属性，非正值回退到 64 后写入 tiling 数据；
- **InferShape / InferDataType**：输出 shape 直接复用 `rel_coord` 的 shape，输出 dtype 复用输入 0 的 dtype（`DT_FLOAT` 由算子原型保证）。

## 4. 与 DeepMD SeA 的差距

若目标是真正的 DeepMD SeA 描述子，当前实现还缺少：

1. 光滑余弦截断函数（smooth cutoff）；
2. 径向基函数展开；
3. 角向/三体项；
4. 邻居维度上的归约与排序；
5. 与 DeepMD 参数布局的对接。

这些内容目前既不在 Kernel 中，也不在参考实现中。接入 DeepMD 模型前必须先补齐，不能直接把本算子当作 SeA 描述子替换。
