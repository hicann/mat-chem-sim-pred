<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Test Report

以下为历史验证结果。当前构建、打包与测试入口见[算子说明](../README.md)。

验证日期：2026-12-16 至 2026-12-17。构建环境：aarch64、CANN 8.5.2。兼容验证目标：`ascend910_93`（由 `Ascend910_9362` msopgen 工程生成）。正式贡献源码同时声明 `ascend910b`、`ascend910_93` 和 `ascend910c`，配置声明不代表各 SOC 均已验证。

| 项目 | 结果 |
|---|---|
| 独立 CMake 配置/编译 | PASS |
| CPU pytest | PASS，3/3 |
| C++ CSR/reference UT | PASS，1/1 |
| msopgen 原型生成 | PASS，kernel 参数顺序与生成签名一致 |
| Host/OpDef 编译 | PASS，`libcust_opmaster_rt2.0.so` |
| Device kernel 编译 | PASS，`ascend910_93` |
| ACLNN API 编译 | PASS，`libcust_opapi.so` 和生成头文件 |
| ACLNN NPU smoke | PASS，`max_abs_err=5.82077e-11`、`max_rel_err=9.09494e-07`、`mismatch_count=0`、`nan_count=0` |
| 非法参数 | PASS，错误 `perm` shape 返回状态 `561002`，未执行 kernel |

ACLNN smoke 使用 `N=2、E=3`，CSR 为 `offsets={0,1,3}`、`csr_e={2,0,1}`、`csr_snd={0,0,1}`，与独立 double-precision Host reference 对比。

## 未运行/限制

- 本机 CANN 8.5.2 不识别新版 `Ascend910c` 标识，因此上述结果属于 `ascend910_93` 兼容验证，不能写成 `Ascend910C` 目标包验证通过。
- 默认完整 msopgen 模板已生成 custom OPP `.run`，并完成隔离安装和安装后 ACLNN smoke；当前 CANN 8.5.2 的 `--framework=aclnn` 简化模板只生成库、不生成 `.run`，不将两种模板的结果混写。
- full-pool 前向实测为 **12.28 ms/layer**，同输入同口径 eager 链为 **89.06 ms/layer**。输入常驻，预热 3 次、计时 10 次；计时段包含公开前向和 CSR 构建，不包含输入生成、H2D、D2H 或 reference，不将结果外推到未测 SOC。
