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
- `cmake/variables.cmake` 的 `MATCHEM_SOCS`：910B / 910C / 950 的目标清单。

边界与现状：

- 共有 **39 个目录**包含 `msopgen/*.json`（`md/` 8 个、`time_series/` 31 个），其中 **21 个纳入常规构建**（分别为 7 和 14）。这只是原型覆盖数，不代表已成功产包。缺少原型时默认跳过；`--package-require-all` 会使本批次失败。
- `mace_conv_tp_fused` 和 `mace_symcon_fused` 各有前向和反向两个 JSON。`scripts/package_opp.sh` 每目录只取 `find` 返回的首个 JSON，不保证顺序，也不会自动合并多份原型。验证时需确认实际覆盖的接口。
- 实机验证记录：`fused_rfft_spectral_filter` 已完成 Ascend910B1 目标打包、隔离安装与 910B3 实机 ACLNN 数值验证（详见 [operator_standard.md](operator_standard.md#6-opp-打包与安装验证)）。
- 真实打包依赖 ARM + CANN 的 `msopgen` 和生成工程的 `build.sh`；本机没有 CANN 时只能做编排级契约验证（`tests/ut/test_package_contract.py`）。
- 打包尚未接入 PR 阻断门禁；待各批次目标算子补齐 `msopgen` 原型与 UT 后，再逐步切换为 Compile 产包 + UT 装包消费。

## 3. 使用方式

在仓根执行。命令行默认 `--framework=tf`，以下显式指定与手动流水线一致的 `aclnn`。建议每批使用独立输出目录；验证所用安装目录必须不存在。

```bash
bash build.sh --package --package-require-all --soc=Ascend910B1 \
  --framework=aclnn --package-out=build_out/opp \
  time_series/fused_rfft_spectral_filter

# 隔离安装与实机 smoke 校验（第三个参数为可选逻辑设备号，如 0；留空则仅校验隔离安装）
bash scripts/verify_opp_package.sh build_out/opp build_out/opp_install 0
```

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

`manifest.json` 记录 SOC、framework、包数量和算子到包文件名的映射。安装验证要求非空清单，逐包检查 vendor 环境、ACLNN 库与头文件及设备二进制。提供设备号时，还需每个算子有 `examples/test_aclnn_<算子名>.cpp`，脚本将其与安装包内的 `libcust_opapi.so` 链接后运行。结果见包目录的 `verification.tsv` 和按包生成的 `.smoke.log`；`not_requested` 表示未做实机验证。

## 4. 打包流程

```text
msopgen gen -i <选中的单份原型.json> -f <framework> -c ai_core-<soc> -lan cpp -out <project>
  → 覆盖 <project>/op_host、<project>/op_kernel 为仓内实现
  → 复制族 common/ 到 project 的 ../common（供 ../../common 头文件使用）
  → cd <project> && bash build.sh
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
