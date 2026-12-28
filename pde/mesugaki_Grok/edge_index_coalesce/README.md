# EdgeIndexCoalesce

面向非结构网格图神经网络（MeshGraphNet / GNS）的图边索引字典序去重、边特征求和与逆映射构造 Ascend C 算子。

## 功能与算法

给定边表 `src[K]`、`dst[K]`、可选边特征 `attr[K, d]` 与节点数 `num_nodes`：

1. 使用 64 位整数键 `key = src * num_nodes + dst` 对输入边按 `(src, dst)` 字典序排序去重，保留自环，支持 `K = 0` 与省略 `attr`；
2. 累加同键所有边的特征得到 `out_attr[K', d]`；
3. 输出每条原始输入边到去重输出位置的逆映射 `inverse[K]`，满足 `out_src[inverse[k]] == src[k]` 且 `out_dst[inverse[k]] == dst[k]`。

Kernel 侧按规模自适应调度：极小图单核、小中规模（`K <= 4096`）片上 `vbitsort`/`vmrgsort4` 多核流水与 `K > 4096` 的分层 64 位基数分桶 + 动态 L2 缓存策略。

## 接口与约束

| 类型 | 名称 | 形状 | dtype | 说明 |
| --- | --- | --- | --- | --- |
| 输入 | `src`, `dst` | `[K]` | `int32` | 源节点与目标节点索引 |
| 输入 | `attr` | `[K, d]`（可选） | `float32` | 边特征，缺省时仅做索引去重 |
| 输出 | `out_src`, `out_dst` | `[K']` | `int32` | 字典序升序的唯一边索引 |
| 输出 | `out_attr` | `[K', d]`（可选） | `float32` | 同键累加后的边特征 |
| 输出 | `inverse` | `[K]` | `int32` | 输入边到输出位置的映射 |
| 属性 | `num_nodes` | 标量 | `int` | 节点数上界 `[1, 1048576]` |

- 规模约束：`K ∈ [0, 8388608]`、`d ∈ [0, 256]`、`K·d <= 2²⁸`。
- 精度判据：`out_src`/`out_dst`/`inverse` 位精确，`out_attr` 相对范数 `<= 1e-5`。

## 构建与测试

```bash
bash build.sh pde/mesugaki_Grok/edge_index_coalesce --soc=Ascend910B1 --test
python -m pytest -q pde/mesugaki_Grok/edge_index_coalesce/tests/test_edge_index_coalesce.py
```

## 验证记录与说明

- **已验证项**：
  - 赛事评测实卡（Ascend 910B4，CANN 9.0.0）：全部 15 组官方用例通过，覆盖基本合并、乱序、自环、全重复、`num_nodes=1`、无 `attr`、`K=0`、64 位大节点键（`num_nodes=2²⁰`）与宽属性 `d=256`（来源：第二届石油和化工行业人工智能创新大赛算子赛道 `EdgeIndexCoalesce` 获奖版本）。
  - 本仓形态验证：已在 WSL Linux + CANN 9.0.0 下通过 `bash build.sh pde/mesugaki_Grok/edge_index_coalesce --soc=Ascend910B1 --test` 与 `pytest` NumPy 参考单测。
- **未验证项（待真机环境补充）**：
  - 本仓 OPP `.run` 独立安装冒烟与 `examples/test_aclnn_edge_index_coalesce.cpp` 真机复跑尚未在无卡本机执行。
