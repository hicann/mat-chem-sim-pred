# 算子包（custom opp）说明

## 1. 为什么需要算子包

`build.sh` 默认只生成库或测试程序，UT 阶段仍需重新编译源码。使用 `--package` 可按目标 SOC 生成符合 CANN custom opp 布局的 `.run` 安装包，供分发和实机测试使用。安装后设置 `ASCEND_CUSTOM_OPP_PATH`，PreSmoke/ST 即可通过 ACLNN 调用包内算子。

## 2. 当前能力与边界

已实现：

- `scripts/package_opp.sh`：msopgen 生成工程 → 覆盖仓内 `op_host/op_kernel` →
  调用生成工程的 `build.sh` → 收集 `custom_opp_*.run`；
- `scripts/verify_opp_package.sh`：检查清单与包文件，计算并记录 `.run` 的 SHA-256（不与外部可信摘要比对），执行隔离安装，并在提供逻辑设备号时运行 ACLNN smoke 验证；
- `build.sh --package`：按 filelist/算子列表/分片选择算子后打包；
- `.gitcode/workflows/opp_package.yml`：手动 ARM 打包与安装验证流水线，上传 OBS；
- `cmake/variables.cmake` 的 `MATCHEM_SOCS`：910B / 910C / 910_93 / 950 的目标清单。

边界与现状：

- 原型覆盖见[交付基线](operator_standard.md#2-当前基线)。缺少原型时默认跳过；`--package-require-all` 会使本批次失败。
- 为同一目录中的多个公开入口提供一份数组格式的 JSON。`mace_conv_tp_fused` 和 `mace_symcon_fused` 分别在同一包内提供前向和反向接口。生成工程以首项创建骨架，`opp/` 中的代码注册全部入口。不要将同名的直调接口与安装后的 ACLNN 接口混用。
- 实机验证记录：`fused_rfft_spectral_filter` 已完成 Ascend910B1 目标打包、隔离安装与 910B3 实机 ACLNN 数值验证（详见 [operator_standard.md](operator_standard.md#6-opp-打包与安装验证)）。
- 真实打包依赖 ARM + CANN 的 `msopgen` 和生成工程的 `build.sh`；本机没有 CANN 时只能做编排级契约验证（`tests/ut/test_package_contract.py`）。
- 打包尚未接入 PR 阻断门禁；待各批次目标算子补齐 `msopgen` 原型与 UT 后，再逐步切换为 Compile 产包 + UT 装包消费。

## 3. 使用方式

在仓根执行。命令行默认 `--framework=tf`，以下显式指定与手动流水线一致的 `aclnn`。建议每批使用独立输出目录；验证所用安装目录必须不存在。

当 CANN 的 aclnn 模板只生成 install 树而没有 `.run` 目标时，`scripts/package_opp.sh` 会用同一份 JSON 在临时目录生成 CANN tf 打包骨架，仅复用其安装脚本和 CPack 配置；实际 Host/kernel/API 实现与 manifest framework 仍来自 aclnn。该适配先构建 `op_kernel_pack`，再执行 install 和 package，不把 tf 用作算子实现，也不把生成代码纳入仓库。

```bash
bash build.sh --package --package-require-all --soc=Ascend910B1 \
  --framework=aclnn --package-out=build_out/opp \
  time_series/fused_rfft_spectral_filter

# 隔离安装与实机 smoke 校验（第三个参数为可选逻辑设备号，如 0；留空则仅校验隔离安装）
bash scripts/verify_opp_package.sh build_out/opp build_out/opp_install 0
```

新增或恢复正式 Ascend C 算子时，按[贡献指南](../../../CONTRIBUTING.md#新增算子准入)逐目录提交证据。
核对 `manifest.json` 包含目标目录，`verification.tsv` 中的 `install` 和 `smoke` 均为 `passed`。
设备示例需校验计算结果，不能只检查程序退出码。未指定设备时只能确认安装，不代表数值验证通过。

一组算子（分片）：

```bash
bash build.sh -f pr_filelist.txt --package --soc=Ascend910B1 --framework=aclnn \
  --package-out=build_out/opp --shard=1/2
```

输出：

```text
build_out/opp/
├── fused_rfft_spectral_filter_custom_opp_linux_aarch64.run
└── manifest.json
```

`manifest.json` 记录 SOC、framework、包数量和文件名。安装时逐包检查 vendor 环境、ACLNN 库、头文件及设备二进制。指定逻辑设备号后，脚本优先编译 `opp/test_aclnn_<算子名>.cpp`，若不存在则使用 `examples/` 下的同名文件，并链接安装包内的 `libcust_opapi.so`。结果见 `verification.tsv` 和 `.smoke.log`；`not_requested` 表示未做实机验证。

## 4. 打包流程

```text
msopgen gen -i <选中的单份原型.json> -f <framework> -c ai_core-<soc> -lan cpp -out <project>
  → 覆盖 <project>/op_host、<project>/op_kernel 为仓内实现
  → 复制族 common/ 到 project 的 ../common（供 ../../common 头文件使用）
  → framework=aclnn 时组合临时 CANN 打包骨架，并先构建 op_kernel_pack
  → 执行 install 和 package（其他 framework 按生成工程 build.sh 执行）
  → 收集 <project>/build_out/custom_opp_*.run
```

## 5. 安装与消费

```bash
bash build_out/opp/fused_rfft_spectral_filter_custom_opp_linux_aarch64.run --install-path=/tmp/matchem-opp
source /tmp/matchem-opp/vendors/customize/bin/set_env.bash
echo "$ASCEND_CUSTOM_OPP_PATH"
```

安装后的目录形如：

```text
/tmp/matchem-opp/vendors/customize/
├── framework/
├── op_api/{include,lib}
├── op_impl/ai_core/tbe/{config,kernel,op_tiling}
└── op_proto/{inc,lib}
```

UT/PreSmoke 验证安装包时，先加载安装目录中的 `set_env.bash`，再编译和运行测试。不要使用源码构建目录中的库。

## 6. 多芯片

`cmake/variables.cmake` 的 `MATCHEM_SOCS` 声明目标与门控级别，不代表 PR 已自动打包或各芯片已通过实测：

| id | SOC_VERSION | 门控 |
|---|---|---|
| 910b | Ascend910B1 | pr |
| 910c | Ascend910C | master |
| 910_93 | Ascend910_9392 | master |
| 950 | Ascend950PR_9579 | master |

每个 SOC 单独打包、单独上传：

```bash
op=time_series/fused_rfft_spectral_filter
bash build.sh --package --framework=aclnn --soc=Ascend910B1 --package-out=build_out/opp_910b "$op"
bash build.sh --package --framework=aclnn --soc=Ascend910C --package-out=build_out/opp_910c "$op"
bash build.sh --package --framework=aclnn --soc=Ascend950PR_9579 --package-out=build_out/opp_950 "$op"
```

CI 侧手动流水线 `opp_package.yml` 用 `soc` 输入选择目标；后续接 PR 门禁时，
每个 SOC 一个 Compile job，UT/PreSmoke 按 SOC 消费对应包。

## 7. 手动流水线

`.gitcode/workflows/opp_package.yml`（`opp-package_mat-chem-sim-pred`）：

- 触发：GitCode Actions 页面手动触发（`workflow_dispatch`）；
- 输入：`soc`（默认 `Ascend910B1`）、`framework`（默认 `aclnn`）、`ops`（空格分隔算子名或路径，默认 `fused_rfft_spectral_filter`）、`device`（可选逻辑设备号，留空则只验证安装）；
- 运行环境：ARM + CANN 容器镜像（详见工作流定义）；
- 输出：打包并运行 `scripts/verify_opp_package.sh` 后，将 `opp_<soc>_<commit>.tar.gz` 通过 OIDC 上传到
  `${{ vars.OBS_PATH }}/opp/<soc>/<commit>/<run_id>/<run_attempt>/`。

该流水线不参与 PR 门禁，失败不影响合入；用于验证打包链路、隔离安装和产出可安装包。
