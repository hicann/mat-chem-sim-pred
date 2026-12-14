# `deepmd_radial_env_descriptor_fused` 上游去重结论

## 结论

在 `ops-nn`、`ops-math` 与 `mat-chem-sim-pred` 中未发现与本算子同语义的融合算子。

## 说明

- 本算子当前是逐元素指数混合（`out = rel_coord + env_scale * exp(rel_coord * radial_weight / nbr_count)`），不是 DeepMD SeA 描述子，因此去重比对的目标也应是同公式的逐元素融合算子。
- 若后续补齐 DeepMD SeA 的截断、径向基与角向项，需要重新对比 `ops-nn` / `ops-math` 中是否已有可复用的描述子或归约算子。
- 去重结论基于当前仓库快照；上游新增算子后应重新检查。
