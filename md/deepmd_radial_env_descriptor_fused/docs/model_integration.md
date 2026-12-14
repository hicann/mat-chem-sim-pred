# `deepmd_radial_env_descriptor_fused` 模型接入说明

## 1. 能否直接替换 DeepMD SeA 描述子

**不能。** 当前算子的真实语义是逐元素指数混合：

```text
out = rel_coord + env_scale * exp(rel_coord * radial_weight / nbr_count)
```

DeepMD-kit 的 SeA（如 `se_e2_a`）描述子至少包含光滑余弦截断、径向基展开、角向项和邻居归约；这些逻辑目前都不在 Kernel 与参考实现中。

## 2. 适合的接入方式

如果模型图中确实存在下面这种逐元素子图，可以用本算子替换：

```text
y = a + c * exp(a * b / n)
```

其中 `a`、`b`、`c` 为同 shape 的 FP32 张量，`n` 为正整数属性。替换前需要确认：

1. 三个输入同 shape、同 dtype、ND 布局；
2. `nbr_count` 与模型中的缩放因子一致且大于 0；
3. 模型没有依赖该子图的自动微分（当前只提供前向）。

## 3. 若要接入真正的 DeepMD 模型

需要先补齐以下能力，再谈端到端接入：

- 光滑余弦截断与径向基函数；
- 角向/三体项；
- 邻居列表或邻居张量的归约；
- 与 DeepMD 参数文件/张量布局的映射；
- 反向传播或明确只支持推理。

在这些能力落地前，建议继续使用 DeepMD-kit 原生实现，避免用本算子得到语义不等价的结果。

## 4. 输入输出提醒

- `rel_coord`、`radial_weight`、`env_scale` 必须同 shape，且至少 2 维；
- 输出 `out` 与 `rel_coord` 同 shape；
- 计算全程 FP32；
- 当前算子未纳入常规构建，接入前需要在目标环境手动执行门禁脚本验证。
