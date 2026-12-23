# Unit Standard v1.2

> 本标准规定算子目录的必需项和可选项、成熟度分级及实现与测试要求。
>
> **v1.2 适用范围**：
> - **不引入「模型层」目录**。目录仍是 `<算法族>/<算子>/` 两层；模型归属只作为 UNIT.yaml
>   的可选字段记录，不改变目录形状。
> - **UNIT.yaml 登记是自愿的**。仓库不要求存量单元全部补齐，也不设 CI 门禁；登记与否
>   只影响该单元能否被自动统计、索引和定级。
> - 定级（L0–L4）是**标注**，不是门禁。当前没有任何流水线会因为级别低而拦 PR。
>
> v1.0 于 2026-10-02 发布后随分支删除；本版是针对当前六族骨架重写并降级落地要求的版本。

## 1. 什么是一个「单元」

一个单元 = **一个可独立编译、独立测试的算子目录**，位于
`md/ pde/ graph/ geometry/ pid/ time_series/` 六个算法族之一下，目录名小写下划线。

判定一个目录是不是单元，只有一条机械标准：

```text
<family>/<unit>/CMakeLists.txt  存在  →  它是一个 ascendc 单元
<family>/<unit>/op.yaml         存在且 backend: pypto  →  它是一个 pypto 单元
```

`cmake/variables.cmake` 的 `MATCHEM_OP_CATEGORIES` 定义族清单，`MATCHEM_SKIP_OPERATORS`
定义暂不纳入常规构建的例外。当前六族有 **89 个算子目录，58 个纳入常规构建，31 个暂缓**，其中 `md/` 为 14 个目录、7 个常规，`time_series/` 为 34 个目录、16 个常规。多阶段或多份原型按目录计一次。详见[算子清单](../zh/op_list.md)，独立 Python 项目另计。目录存在不代表已通过编译或验证。

## 2. 目录契约

以下为 Ascend C 推荐布局；PyPTO 的声明、构建和测试见[后端说明](../zh/appendix/operator_backend.md)。

```text
<family>/<unit>/
├── UNIT.yaml                 # 可选：单元元数据（见第 3 节）。不登记也能构建
├── README.md                 # 必需：功能 / 场景 / 输入输出 / 构建测试命令 / 适用性能摘要或未测说明
├── CMakeLists.txt            # 必需：声明式构建入口（add_matchem_operator），不引用单元目录外路径
├── msopgen/*.json             # 新纳入常规构建的 Ascend C 算子须提供原型
├── docs/
│   ├── algorithm.md          # 数学定义、边界条件、NPU 实现策略、精度阈值前置声明
│   ├── api_reference.md      # API、shape、dtype、workspace、错误条件
│   ├── benchmark.md          # 环境、命令、规模、计时口径、数据
│   └── test_report.md        # 实测：max_abs_err / max_rel_err / mismatch_count / nan_count
├── op_host/
│   ├── <op>_def.cpp          # 算子原型注册
│   ├── <op>_tiling.cpp       # 硬约定：参与编译的 tiling 文件必须含 _tiling
│   └── <op>_tiling.h
├── op_kernel/
│   ├── <op>.cpp              # __aicore__ 入口
│   └── <op>.h
├── examples/
│   └── test_aclnn_<op>.cpp   # 可独立运行的 ACLNN smoke
├── reference/
│   └── reference.py          # 可选布局，独立正确性基准也可放在测试或共享模块
└── tests/
    ├── test_<op>.py          # 四类用例：小规模确定性 / 随机 / 边界 / 非法参数
    ├── benchmark_<op>.py
    └── ut/op_kernel/test_<op>.cpp   # GTest 单元测试
```

正式算子 PR 的基本交付项按贡献指南执行；实验性单元仍可按形态裁剪 `examples/`，并说明原因。
README 应包含算法、API、精度阈值和验证说明，也可链接到共享文档；
不要求将这些内容拆分成四份 Markdown 文件。独立正确性基准不限定 `reference/` 路径，
可采用 NumPy/PyTorch/C++、共享实现、golden 或测试中的确定性预期结果，并说明来源和验证方式。

`CMakeLists.txt` 采用社区形态：**只声明、不引用单元目录外的路径**。工具链探测与目标定义由
仓根 `cmake/op_prelude.cmake` 和 `cmake/operator.cmake` 提供（顶层 include 一次），单元里只写：

```cmake
add_matchem_operator(NAME <op>)
```

统一构建从仓根选择一个常规算子。只有目标算子文档明确支持时才直接配置子目录：

```bash
op=md/mace_scatter_mul_add
MATCHEM_REQUIRE_CANN=1 bash build.sh "$op"
# 或手动从仓根配置并编译
MATCHEM_REQUIRE_CANN=1 cmake -S . -B "build/$op" -DMATCHEM_OP="$op" -DCMAKE_BUILD_TYPE=Release
cmake --build "build/$op" -j 2
```

从仓根配置可以复用工具链探测和目标定义，无需子目录自行引入仓根脚本。`MATCHEM_REQUIRE_CANN=1` 可避免缺工具链时仅完成配置而跳过编译。

存量算子的目标组合实测有 24 种，因此 `cmake/operator.cmake` 除了通用的
`add_matchem_operator()`，另有三个**形态函数**，只覆盖归一后完全一致的三组：
`matchem_add_kernel_host_opdef()`（graph 11 个）、`matchem_add_kernel_opdef()`（time_series 扫描类 7 个）、
`matchem_add_kernel_host_opdef_cli()`（pid 指标类 5 个）。其余形态保持逐条书写——
宁可有 24 种明确写法，也不做一个参数几十个的万能宏。

`docs/`、`reference/`、`tests/ut/` 的文件组织可按单元形态裁剪，实验性单元的 `examples/` 也可裁剪；README 应说明相应内容和
正确性基准实际放在哪里，不必为已有等价内容补空目录或重复文档。测试和精度要求仍按第 6 节执行。

性能材料按 CONTRIBUTING 第 5.6 节区分新增功能、性能优化和正式性能发布，不设统一加速倍数门槛。
首次功能适配可提交代表性初测或注明缺少环境等未测原因；优化与性能发布须给与声明相符的可复现证据。

`op_host/` 的 `_tiling` 命名是 CANN 编译系统的硬约定，不是风格偏好：参与编译的 tiling
文件不带 `_tiling` 时构建系统不识别，会表现为「编译过了但 tiling 没生效」这类假绿。

## 3. UNIT.yaml（可选登记）

字段的权威定义是下面的 schema 片段。当前仓内还没有独立的 schema 文件，等登记量起来
再拆出 `docs/standards/UNIT.schema.json`（见第 9 节）。

```json
{
  "type": "object",
  "additionalProperties": false,
  "required": ["name", "family", "owner", "maturity", "soc_verified", "cann",
               "dtypes", "implementation", "precision", "last_verified", "scenarios"],
  "properties": {
    "name":         {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
    "family":       {"type": "string", "enum": ["md", "pde", "graph", "geometry", "pid", "time_series"]},
    "owner":        {"type": "string", "minLength": 1},
    "maturity":     {"type": "string", "enum": ["L0", "L1", "L2", "L3", "L4"]},
    "soc_verified": {"type": "object", "required": ["ascend910b", "ascend910_93", "ascend950"],
                     "properties": {"ascend910b": {"type": "boolean"},
                                    "ascend910_93": {"type": "boolean"},
                                    "ascend950": {"type": "boolean"}}},
    "cann":         {"type": "string", "pattern": "^[0-9]+\\.[0-9]+(\\.[0-9]+)?$"},
    "dtypes":       {"type": "array", "minItems": 1,
                     "items": {"type": "string", "enum": ["float16", "float32", "bfloat16",
                                                          "int32", "int64", "uint8", "bool"]}},
    "implementation": {"type": "array", "minItems": 1,
                       "items": {"type": "string", "enum": ["ascend-c", "pypto"]}},
    "precision":    {"type": "object", "required": ["max_abs_err", "max_rel_err"],
                     "properties": {"max_abs_err": {"type": ["number", "null"]},
                                    "max_rel_err": {"type": ["number", "null"]}}},
    "last_verified": {"type": "string", "format": "date"},
    "scenarios":    {"type": "array", "minItems": 1, "items": {"type": "string"}},

    "benchmark_baseline": {"type": ["object", "null"]},
    "model":        {"type": "string"},
    "paper":        {"type": ["string", "null"]},
    "upstream":     {"type": ["string", "null"]}
  }
}
```

必填 11 项，可选 4 项。三条填写纪律：

1. **`precision` 只填实测值**。没测就填 `null`，并在 PR 说明缺什么；禁止把估计值写成实测值。
2. **`soc_verified` 只填实机验证过的结果**。编译通过不算验证。
3. **`paper` / `model` 可省略，禁止编造**。`paper` 允许 `null`，`model` 若填写则必须是字符串。

带注释的完整示例：

```yaml
name: lennard_jones                 # 必须等于目录名
family: md                          # 必须是路径第一段
owner: 刘非 (@Magic_LF)             # 责任到人，不接受空值
maturity: L2                        # 见第 5 节

soc_verified:
  ascend910b: true                  # 910B
  ascend910_93: false               # 910C
  ascend950: false                  # 950

cann: "8.0"                         # 验证所用 CANN 版本
dtypes:
  - float32
implementation:
  - ascend-c

precision:                          # 与 docs/algorithm.md 的前置声明一致
  max_abs_err: 4.21e-06
  max_rel_err: 2.1e-03

benchmark_baseline: null            # 无真实基线时必须 null
# model: 示例模型名                 # 可选：仅作文档索引，不改目录
paper: null                         # 可选：arXiv / DOI / 会议名
upstream: null                      # 可选：PyG 类名 / HF 模型 id

last_verified: "2026-02-01"
scenarios:
  - md_molecular_simulation
```

## 4. 登记什么时候做

以下三种情况建议登记或更新 `UNIT.yaml`：

| 场景 | 为什么建议登记 |
|---|---|
| 新增单元 | 可随目录变更一并评审元数据 |
| 要参与对外统计 / 旗舰 E2E | `docs/zh/op_list.md`、README 能力矩阵的成熟度标注要有依据 |
| 精度或 SOC 覆盖发生变化 | 通过 `precision` / `soc_verified` 记录最新实测结果 |

存量单元可随日常 PR 逐步登记，未登记无需说明原因。

## 5. 成熟度分级（标注用，非门禁）

| 级别 | 门槛 |
|---|---|
| **L0 experimental** | 目录骨架 + 算法说明草稿（可合并 README）+ owner |
| **L1 alpha** | Host + kernel 编译通过；独立正确性基准存在；参数校验完整；小规模确定性输入对齐；910B 单 SOC |
| **L2 beta** | 算法/API/验证说明初稿（可合并 README）；随机 / 边界 / 非法参数用例齐全；精度达标（阈值前置声明）；benchmark 初测；910B CI 绿灯 |
| **L3 production** | 文档定稿 + 测试报告内容（可合并 README）；全量精度指标；性能不劣于基线；910B + 910C + 950 三代 SOC 验证 |
| **L4 certified** | 至少一个旗舰场景 E2E 集成通过；owner 维护承诺；安全与许可证扫描全过 |

规则：级别只升不降，但可冻结；连续两个季度无 owner 响应的 L3 / L4 降为 archived。

## 6. 三条硬语义规则

1. **独立的 reference / golden / 解析预期值是正确性基准**，不限定目录或文件名。禁止为了让测试通过去改基准反向拟合错误实现。
2. **Host 职责不下沉 kernel**。参数、shape / dtype、workspace、tiling 校验属于 Host；
   kernel 只处理已验证的设备端计算。
3. **测试必须覆盖四类用例**：小规模确定性、随机、边界、非法参数。

这三条与登记无关——它们对**所有**单元始终有效，不管有没有 UNIT.yaml。

## 7. 命名与术语

- 单元目录：小写下划线，描述**计算阶段**而不是模型名（`dimenet_triplet_angle_fused`，
  不是 `dimenet`）。
- `op_host/` 参与编译的 tiling 文件：必须含 `_tiling`。
- 只使用官方名称 **Ascend C** / **PyPTO**，禁止自造缩写与已废弃的内部简称。
- 「单元」= 一个算子目录；「登记」= 在该目录放 UNIT.yaml；「定级」= 写 `maturity`。

## 8. 存量缺口（2026-10 实测，60 个单元）

以下保留当时的 60 个单元作为历史分母，不代表当前目录规模。最新构建范围见第 1 节；原型覆盖见[交付基线](../zh/appendix/operator_standard.md#2-当前基线)。

| 项 | 覆盖 | 缺口 |
|---|---|---|
| UNIT.yaml | 0 / 60 | 本版不强制，属正常状态 |
| README.md | 57 / 60 | `pde/pinn`、`pde/fno`、`pde/deeponet` |
| docs/algorithm.md | 52 / 60 | 8 个 |
| docs/api_reference.md | 49 / 60 | 11 个 |
| docs/benchmark.md | 47 / 60 | 13 个 |
| docs/test_report.md | 39 / 60 | 21 个（L3 门槛） |
| reference/ | 21 / 60 | 39 个（仅目录计数，须结合等价正确性基准核查） |
| `tests/test_<op>.py` | 56 / 60 | 4 个 |
| tests/ut/op_kernel | 29 / 60 | 31 个 |
| tests/benchmark_* | 30 / 60 | 30 个 |
| `_tiling` 命名 | 18 / 60 | 需逐个确认（部分单元确无 tiling 阶段） |
| README 引论文出处 | 3 / 60 | 模型溯源几乎为零 |

以上是历史文件路径统计，不等于正确性基准的实际覆盖率；共享实现、golden 和测试内的解析
预期值均可能不在 `reference/` 中。应优先核查实际测试是否使用独立基准，而不是补齐空目录。

## 9. 后续演进（本版明确不做）

| 候选 | 前置条件 |
|---|---|
| 拆分 `docs/standards/UNIT.schema.json` + 校验脚本 | 登记量 ≥ 10 个，才值得维护第二份定义 |
| 在 CI 里校验已登记的 UNIT.yaml | 先有 schema 文件与脚本，且社区 CodeCheck 的规则对齐后再启用 |
| 引入「模型层」目录（`<family>/<model>/<unit>/`） | 模型归属稳定、且同模型 ≥2 单元成为常态 |
| 把定级接成门禁（R7 棘轮） | 见上一行，且需要先核查独立正确性基准与测试报告内容（可合并 README） |

## 10. 变更记录

| 版本 | 变更 |
|---|---|
| v1.0（2026-10-02，已废弃） | 首版：目录契约、UNIT.yaml 12 字段、L0–L4、三条硬规则 |
| v1.2（本版） | 对齐六族骨架；去掉模型层要求；UNIT.yaml 改为自愿登记；定级降为标注；补存量缺口实测与演进前置条件 |
