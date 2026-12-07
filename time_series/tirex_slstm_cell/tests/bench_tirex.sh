# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

echo BENCH_MARK
cd /home/ql2025/work/tslib_cann_ops_dev
source /usr/local/Ascend/ascend-toolkit/set_env.sh
CANN=/usr/local/Ascend/ascend-toolkit/latest
M=build/msopgen_tirex_slstm_cell/build_out
SOC=ascend910b
KDIR=$M/op_kernel/kernel
CFG=$KDIR/config/$SOC
python3 build/msopgen_tirex_slstm_cell/cmake/util/ascendc_ops_config.py -p "$KDIR/$SOC" -s "$SOC" -o "$CFG" 2>/dev/null
VENDOR=$M/custom_opp_vendor
rm -rf "$VENDOR"; mkdir -p "$VENDOR/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64"
ln -sfn "$PWD/$KDIR" "$VENDOR/op_impl/ai_core/tbe/kernel"
ln -sfn "$PWD/$M/op_host/libcust_opmaster_rt2.0.so" "$VENDOR/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so"
export ASCEND_CUSTOM_OPP_PATH=$PWD/$VENDOR
export LD_LIBRARY_PATH=$PWD/$M/autogen:$PWD/$M/op_api/lib:$CANN/lib64:$CANN/runtime/lib64:$LD_LIBRARY_PATH
for args in "64 64 512 4 8 1" "64 128 512 4 5 1" "16 64 512 4 5 1" "8 32 256 4 5 1"; do
  ./build/tirex_slstm_cell_probe $args 2>&1 | grep -E "PERF|CHECK"
done
echo BENCH_END
