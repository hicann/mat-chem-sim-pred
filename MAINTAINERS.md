# 维护团队与参与方

本文件是 mat-chem-sim-pred 仓库维护团队与参与方的唯一权威清单。结构参考 CANN 社区 SIG 仓库（如 [ops-nn SIG](https://gitcode.com/cann/community/blob/master/CANN/sigs/ops-nn/README.md)）：仓库 README 与 CONTRIBUTING.md 只保留入口，成员名单、参与方分工、角色职责与协作机制集中在本文件维护。贡献流程本身见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 1 概述

mat-chem-sim-pred 由多家单位联合建设，按 CANN 社区惯例设 **Maintainer** 和 **Committer** 两级角色：

- **Maintainer**：负责仓库技术路线、目录与交付件标准、版本发布、合入决策与跨单位协调。
- **Committer**：负责日常代码检视、Issue 分发、CI 门禁处理和算子族维护。
- **贡献者**：提交 Issue、方案与 PR 的社区开发者，可持续贡献经 Maintainer 提名晋升为 Committer。

## 2 职责与范围

仓库面向研发与生产两类负载建设材料、化学与流程工业算子，范围按算子族划分：

| 领域 | 目录 | 内容 |
|------|------|------|
| 分子与材料模拟 | `md/` | 经典分子动力学基础计算（LJ、GAFF2、PME、SHAKE、Velocity Verlet、DPD）与 DeepMD 描述子 |
| 连续介质仿真 | `pde/` | AI for PDE 推理算子（PINN、FNO、DeepONet）及 `pde_common` 公共层 |
| 图学习 | `graph/` | 图神经网络消息传递、注意力聚合、图池化与 CSR 稀疏传播类算子 |
| 点云与分子几何 | `geometry/` | 最远点采样、球查询、PPF、DimeNet/GemNet 几何量计算 |
| PID 整定 | `pid/` | PID 模型辨识、残差诊断、整定、候选仿真与性能评估 |
| 生产时序 | `time_series/` | SSM 扫描、lag 聚合、LSH 分桶与 TimesNet/KAN/Anomaly Transformer/RFFT 融合算子 |
| 实验区 | `experimental/` | 未成熟算子与 Python 参考实现（`dao`、`small_data`、`matrca`） |
| 公共设施 | `common/`、`cmake/`、`scripts/`、`tests/ut/` | 跨算子公共层、构建配置、构建与测试脚本、目录契约测试 |

边界与协作：

- 通用基础能力（基础数学、张量操作、测试套件、性能工具）优先复用 CANN 社区公共仓（`opbase`、`ops-math`、`ops-tensor`、`ops-test-kit`、`oam-tools` 等），不在本仓库重复建设。
- 具备通用价值的算子可向 CANN 社区上游仓（如 `ops-nn`、`ops-math`）孵化或反哺；是否上游化由 Maintainer 与对应 SIG 沟通后决定。
- 安全漏洞按 [SECURITY.md](SECURITY.md) 的私有渠道上报，不在公开 Issue 中披露细节。

## 3 参与方

| 参与方 | 角色 | 主要负责方向 | 对应成员 |
|--------|------|--------------|----------|
| 华为技术有限公司 | 发起与主导单位 | CANN / Ascend C 算子工程实现与性能优化、Tiling 与 Kernel 设计、构建与 CI 流水线、版本发布 | 黄剑兴、张玉橙、刘达林、刘非、刘海东、马博文、赵俊、郑柳琪、张强豪、李姝漫 |
| 中国科学院大连化学物理研究所 | 联合共建单位 | 分子模拟与 AI for PDE 科学计算场景、算法设计、CPU reference 与精度口径 | 周吉彬 |
| 中国石油天然气股份有限公司（中石油（北京）数智研究院有限公司） | 联合共建单位 | 炼化与流程工业过程控制、PID 整定与时序预测场景落地与工业验证；数智化场景、算力与数据基础设施、工业智能体应用验证与推广 | 高菲、高梓博；数智院待补充 |
| 中国天辰工程有限公司 | 联合共建单位 | 化工工程设计与 EPC 场景、工艺包与工程数据、流程工业落地验证 | 待补充 |
| 龙讯旷腾 | 联合共建单位 | 材料计算与分子模拟场景、第一性原理与机器学习势方向、材料数据与精度对照 | 待补充 |
| 深圳蜂巢互联 | 联合共建单位 | 流程工业数据接入与工业互联网场景验证、落地对接 | 待补充 |

表中成员均来自上述参与方。个人邮箱（gmail / 163 / qq 等）仅作联系方式，不代表单位归属。外部个人贡献者经持续贡献并获 Maintainer 提名后，作为新的参与方或 Committer 增补。

各参与方的分工说明：

| 参与方 | 分工说明 |
|--------|----------|
| 华为技术有限公司 | 提供 CANN 软件栈与 Atlas A2/A3 验证环境，牵头目录契约、算子交付件标准、构建与测试流水线，并承担对外版本发布。 |
| 中国科学院大连化学物理研究所 | 面向化工与材料科研场景提出算子需求，负责相关算法的数学定义、参考实现与精度阈值，参与需求评审。 |
| 中国石油天然气股份有限公司（中石油（北京）数智研究院有限公司） | 面向炼化生产过程提出控制与预测类算子需求，负责工业数据场景验证与效果评估；由所属数智院提供算力、数据与工业智能体落地条件，参与场景验证与推广。 |
| 中国天辰工程有限公司 | 面向化工工程设计与 EPC 提出算子需求，提供工艺包、工程数据与设计场景，参与精度口径与落地验证。 |
| 龙讯旷腾 | 面向材料计算与分子模拟提出算子需求，提供材料计算场景、数据与精度对照口径，参与相关需求评审。 |
| 深圳蜂巢互联 | 面向流程工业生产现场提出数据接入与场景验证需求，参与工业落地评估和对接。 |

参与方或成员发生变更时，由 Maintainer 更新本文件，并在 PR 中说明变更原因；新增参与方需在 PR 描述中注明合作背景和负责方向。

## 4 成员

### 4.1 Maintainer 列表

| 姓名 | 邮箱 | 所属参与方 |
|------|------|------------|
| 黄剑兴 | huangjianxing4@huawei.com | 华为技术有限公司 |
| 张玉橙 | zhangyucheng23@huawei.com | 华为技术有限公司 |
| 周吉彬 | zhoujibin@dicp.ac.cn | 中国科学院大连化学物理研究所 |
| 高菲 | gaofei06@petrochina.com.cn | 中国石油天然气股份有限公司（中石油（北京）数智研究院有限公司） |

### 4.2 Committer 列表

| 姓名 | 邮箱 | 所属参与方 |
|------|------|------------|
| 刘非 | liuf23357@gmail.com | 华为技术有限公司 |
| 刘海东 | aliutec@163.com | 华为技术有限公司 |
| 高梓博 | gaozibo@petrochina.com.cn | 中国石油天然气股份有限公司（中石油（北京）数智研究院有限公司） |
| 马博文 | iambowen.m@qq.com | 华为技术有限公司 |
| 刘达林 | liudalin@huawei.com | 华为技术有限公司 |
| 赵俊 | roomdream@qq.com | 华为技术有限公司 |
| 郑柳琪 | 2557692481@qq.com | 华为技术有限公司 |
| 张强豪 | 1964035193@qq.com | 华为技术有限公司 |
| 李姝漫 | 1404537011@qq.com | 华为技术有限公司 |

> 所属参与方按实际归属登记，个人邮箱仅为联系方式、不代表单位；如需调整请提交 PR 并说明原因。

### 4.3 领域分工

| 领域 | 目录 | 检视与维护 |
|------|------|------------|
| 分子与材料模拟 | `md/` | Maintainer + Committer，按 PR 指派 |
| 连续介质仿真 | `pde/` | Maintainer + Committer，按 PR 指派 |
| 图学习 | `graph/` | Maintainer + Committer，按 PR 指派 |
| 点云与分子几何 | `geometry/` | Maintainer + Committer，按 PR 指派 |
| PID 整定 | `pid/` | Maintainer + Committer，按 PR 指派 |
| 生产时序 | `time_series/` | Maintainer + Committer，按 PR 指派 |
| 构建、CI 与发布 | `cmake/`、`scripts/`、`.gitcode/workflows/` | 华为技术有限公司维护团队 |

> 具体 PR 的检视人由 Maintainer 按改动目录指派；长期领域负责人确定后在此表补充姓名。

## 5 角色职责与合入流程

沿用 CANN 社区的评审闭环：

1. **Issue 先行**：新增算子、新增接口或修改代码流程等非简单修复，先在 [Issue](https://gitcode.com/cann/mat-chem-sim-pred/issues) 提交说明背景、价值与设计方案。
2. **方案评审**：Maintainer 与相关参与方在 Issue 中确认方案与算子族归属，结论回写到 Issue。
3. **提交 PR**：按 [CONTRIBUTING.md](CONTRIBUTING.md) 的交付件要求提交，签署 CLA，PR 描述写明变更范围、测试命令与结果。
4. **CI 门禁**：PR 事件自动触发流水线，也可评论 `/compile` 手动重跑，检查项为代码编译、静态检查、参考测试与 UT。
5. **Committer 检视**：检视通过后按社区惯例以 `/lgtm` 标识。
6. **Maintainer 合入**：最终审核通过后以 `/approve` 标识并合入。

角色职权：

- **Committer**：可检视并批准自己负责领域的 PR，处理 Issue 分派（`/assign`），但无最终合入权。
- **Maintainer**：拥有合入权，负责版本与分支策略、成员晋升与移除、对外沟通和跨单位协调。
- **晋升路径**：持续贡献并获得现有 Committer 推荐的贡献者，经 Maintainer 在本文件与仓库公告中公示后生效。

## 6 社区运作

### 6.1 沟通渠道

- **[Issue](https://gitcode.com/cann/mat-chem-sim-pred/issues)**：缺陷、需求与文档问题反馈。
- **[Discussions](https://gitcode.com/cann/mat-chem-sim-pred/discussions)**：提问、想法交流与方案预讨论。
- **PR 评论区**：与本 PR 直接相关的问题，直接 @ 对应 Committer 或 Maintainer。
- **安全漏洞**：按 [SECURITY.md](SECURITY.md) 私有上报。

### 6.2 评审节奏

- 需求与方案评审以 Issue 记录为准；涉及 CANN 社区公共能力变更时，同步申报对应 SIG 议题。
- PR 检视意见在 PR 评论区闭环；长期未推进的 PR 由 Maintainer 提醒或与作者确认是否关闭。
- 例行会议、议题申报与纪要沿用 CANN 社区对应 SIG 的安排，仓库内不单独维护会议日历。

## 7 仓库清单

- 主仓库：<https://gitcode.com/cann/mat-chem-sim-pred>
- 贡献指南：[CONTRIBUTING.md](CONTRIBUTING.md)
- 路线图：[roadmap.md](roadmap.md)
- 算子清单：[docs/zh/op_list.md](docs/zh/op_list.md)
- 安全声明：[SECURITY.md](SECURITY.md)
- 变更记录：[CHANGELOG.md](CHANGELOG.md)
- 许可证：[Apache 2.0](LICENSE)
