/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// mace_scatter_mul_add 的 torch 通路（direct-invoke）
//
// CSR 构建策略（Developer 阶段架构裁定，实测依据见 op_kernel 头注）:
//   ★ 内核内计数排序（S-pipe 标量写 localCnt → MTE2 行读）在 dav-2201 上不可行
//     （S-pipe GM 写对 MTE2 读不可见；实验证据: MTE3 魔数可读回、S 增量不可见）。
//   ★ CSR 改由 host 侧 device torch 算子构建（零 D2H/同步）:
//       perm = stable sort(rcv as f32)        —— AiCore 原生 1.3ms（i32/i64 落
//                                                AiCpu 170-215ms，实测坑）
//       offsets = searchsorted(sorted_rcv, arange(N+1), left)  = excl prefix
//       csr_e = perm,  csr_snd = sender[perm]
//     跨 kernel GM 一致性由 stream 顺序保证；段内序 = 边 id 升序（stable）。
//
// Phase-3（mace_sma_wrapper_slim，DESIGN D2/D3/D5/D6/D7）：host 路径重做 ——
//   ★ 根因修复（D2）：原路径两条 pageable 源 aclrtMemcpyAsync（tiling 12B ←
//     栈上 td【UB】；perm 6KB ← 静态表）在本栈隐式等待整条 stream 排空（等效
//     全流屏障，trace 实测 layer0 span 97ms 中 96.7ms 阻塞）。重做后：
//       - perm 6KB 常量表 → per-device device 常驻缓存（首次 pinned 源上传 +
//         真同步【LOW-3 钉死：async + aclrtSynchronizeStream】，此后只读零拷贝；
//         pinned 失败 fail-soft 回退一次性 pageable 路径【静态表源，持久内存，
//         非栈 UB】并 TORCH_WARN_ONCE）
//       - tiling 12B → (deviceId, stream) 槽位 + (blockNum,n,e) 变更检测 +
//         3×narrow(0,i,1).fill_() 设备侧更新（int32 标量随 aclnn 参数下发，
//         零 H2D、零 host 源；同 stream 值不变则零开销）。栈源 UB 随根因一并消除。
//   ★ D5：vector core 数进程内按 deviceId 静态缓存（mutex 守护）；
//         aclrtGetDevice（TLS 级）保留逐次调用。
//   ★ D6：两入口共享 launch 段私有函数 LaunchSmaKernel（守卫/CSR 差异在入口，
//         tiling/perm/flush/launch 公共）。
//   ★ D7：launch 前 stream(true) 单点 flush 保留（TASK_QUEUE 纪律：fill/CSR
//     构建算子懒入 task queue，ASC 直接 launch 不经队列，不 flush 则内核可能
//     先于 fill/CSR 落流读旧数据 → 507035/静默错数）。原 CSR 构建前第一处
//     flush 移除（任务队列 FIFO 保证相对流序；M1 gate 50 连调逐位对拍实证）。
//   ★ D3：新入口 mace_scatter_mul_add_with_csr（CSR 三元组必填，跳过 CSR
//     重建；storage padding 守卫不满足则物化 padded 拷贝并回显——MED-1：
//     守卫含 is_contiguous，strided dim-1 视图不得静默绕过）。
//
// 泄漏式单例（LOW-4）：per-device/（device,stream）静态缓存持 at::Tensor，
//   以 new 不 delete 的 leaky 单例承载，绕开静态析构与 NPU runtime 销毁序冲突。
// 多线程假设（LOW-7 声明）：单 host 线程 per stream（引擎成立）；槽位读改写
//   全部置于 mutex 内（check-then-skip 竞态免疫）。
// 输出: out 为 at::empty + kernel 全行写出（空段 receiver 行 = 零化 acc 写出）。

#include <torch/extension.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

#include "../op_kernel/mace_scatter_mul_add_tiling.h"
#include "ops.h"
#include "third_party/acl/inc/acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

// Torch direct-launch 使用独立的 C++ 入口，与 ASC 生成的 C++ 修饰 host stub 保持一致；
// formal OPC 的 extern "C" 入口不受影响。stream 按 void* 传递。
void mace_scatter_mul_add_direct(uint32_t blockDim, void* l2Ctrl, void* stream, uint8_t* nodeFeats, uint8_t* edgeAttrs,
                                 uint8_t* tpWeights, uint8_t* offsets, uint8_t* csrE, uint8_t* csrSnd, uint8_t* perm,
                                 uint8_t* out, uint8_t* workspace, uint8_t* tiling);

namespace ascend_kernel
{

namespace
{

// 写出行固定 Gather 置换表（host 一次性构建，与 kernel 布局契约一致）：
//   out[i]（i = off_B + u*d_B + m）← acc[p][u]（p = yoff_B + m）
//   perm[i] = (p(i) * 96 + u(i)) * 4  —— Gather 的 srcOffset 单位 = 字节
const std::vector<int32_t>& SmPermTable()
{
    static const std::vector<int32_t> table = []
    {
        std::vector<int32_t> perm(MACE_SMA_OUT_DIM, 0);
        const std::array<uint32_t, 4> dims = {MACE_SMA_BLOCK_DIMS[0], MACE_SMA_BLOCK_DIMS[1], MACE_SMA_BLOCK_DIMS[2],
                                              MACE_SMA_BLOCK_DIMS[3]};
        const std::array<uint32_t, 4> offs = {MACE_SMA_BLOCK_OFFS[0], MACE_SMA_BLOCK_OFFS[1], MACE_SMA_BLOCK_OFFS[2],
                                              MACE_SMA_BLOCK_OFFS[3]};
        const std::array<uint32_t, 4> yoffs = {MACE_SMA_YBLOCK_OFFS[0], MACE_SMA_YBLOCK_OFFS[1],
                                               MACE_SMA_YBLOCK_OFFS[2], MACE_SMA_YBLOCK_OFFS[3]};
        for (uint32_t b = 0; b < 4; ++b)
        {
            for (uint32_t u = 0; u < MACE_SMA_NUM_U; ++u)
            {
                for (uint32_t m = 0; m < dims[b]; ++m)
                {
                    const uint32_t i = offs[b] + u * dims[b] + m;
                    perm[i] = static_cast<int32_t>(((yoffs[b] + m) * MACE_SMA_NUM_U + u) * sizeof(float));
                }
            }
        }
        return perm;
    }();
    return table;
}

// ---------------------------------------------------------------------------
// Phase-3 host 常驻资源（D2/D5；leaky 单例 LOW-4；mutex 守护 LOW-7）
// ---------------------------------------------------------------------------
struct SmaTilingSlot
{
    at::Tensor t;           // int32[3] —— 与 MaceScatterMulAddKernelTiling 12B 同布局
    uint32_t blockNum = 0;  // 上次提交到 GM 的值（变更检测）
    uint32_t n = 0;
    uint32_t e = 0;
    bool valid = false;
};

struct SmaHostResident
{
    std::mutex mu;
    std::map<int32_t, at::Tensor> permByDev;                               // D2.1: perm 6KB per-device 常驻
    std::map<int32_t, int64_t> vecCoresByDev;                              // D5: vector core 数 per-device 缓存
    std::map<std::pair<int32_t, void*>, SmaTilingSlot> tilingByDevStream;  // D2.2: (dev,stream) 槽
};

SmaHostResident& SmResident()
{
    static SmaHostResident* inst = new SmaHostResident();  // leaky（LOW-4：不析构）
    return *inst;
}

// D5：vector core 数进程内按 deviceId 缓存（首查 ~25us 驱动查询，此后零成本）
uint32_t SmBlockNum(int32_t deviceId, int64_t n)
{
    auto& r = SmResident();
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = r.vecCoresByDev.find(deviceId);
    if (it == r.vecCoresByDev.end())
    {
        int64_t cores = 0;
        const aclError ret = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores);
        TORCH_CHECK(ret == ACL_SUCCESS && cores > 0, "failed to get NPU vector core count, ret=", ret);
        it = r.vecCoresByDev.emplace(deviceId, cores).first;
    }
    return static_cast<uint32_t>(it->second < n ? it->second : n);
}

// D2.2：tiling 持久槽 + 变更检测 + 设备侧 fill（默认路径）。
//   值不变 → 零开销；变更 → 3×1 元素 fill_（int32 标量随 aclnn 参数下发，
//   懒入 task queue，由 LaunchSmaKernel 的 launch 前 flush 提交）。
//   语义等价于 memcpy 路径：GM 12 字节完全相同（整型精确、无舍入）。
at::Tensor SmTilingSlot(int32_t deviceId, aclrtStream stream, uint32_t blockNum, uint32_t n, uint32_t e,
                        const at::TensorOptions& opts)
{
    auto& r = SmResident();
    std::lock_guard<std::mutex> lk(r.mu);
    SmaTilingSlot& slot = r.tilingByDevStream[{deviceId, reinterpret_cast<void*>(stream)}];
    if (!slot.valid || slot.blockNum != blockNum || slot.n != n || slot.e != e)
    {
        if (!slot.valid)
        {
            slot.t = at::empty({3}, opts.dtype(at::kInt));  // 12B = {blockNum, nTotal, eTotal}
        }
        slot.t.narrow(0, 0, 1).fill_(int64_t(blockNum));
        slot.t.narrow(0, 1, 1).fill_(int64_t(n));
        slot.t.narrow(0, 2, 1).fill_(int64_t(e));
        slot.blockNum = blockNum;
        slot.n = n;
        slot.e = e;
        slot.valid = true;
    }
    return slot.t;  // 引用计数自增（零分配零拷贝）
}

// D2.1：perm 6KB 常量 → per-device device 常驻缓存。
//   首次：pinned host 源 + aclrtMemcpyAsync + aclrtSynchronizeStream（LOW-3 钉死为
//   真同步——跨 stream 只读可见性由本次上传完成保证；warmup 性质，每进程一次）。
//   fail-soft：pinned 分配/拷贝失败 → 一次性 pageable 路径（静态表源持久，非 UB）。
//   此后：零拷贝零分配，直接返回缓存张量（只读）。
at::Tensor SmPermDevice(int32_t deviceId, const at::TensorOptions& opts, aclrtStream stream)
{
    auto& r = SmResident();
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = r.permByDev.find(deviceId);
    if (it != r.permByDev.end())
    {
        return it->second;
    }
    const int64_t bytes = static_cast<int64_t>(MACE_SMA_OUT_DIM) * sizeof(int32_t);
    at::Tensor permT = at::empty({static_cast<int64_t>(MACE_SMA_OUT_DIM)}, opts.dtype(at::kInt));
    bool ok = false;
    void* hostPinned = nullptr;
    if (aclrtMallocHost(&hostPinned, static_cast<size_t>(bytes)) == ACL_SUCCESS)
    {
        const std::vector<int32_t>& perm = SmPermTable();
        std::copy(perm.begin(), perm.end(), static_cast<int32_t*>(hostPinned));
        aclError ret = aclrtMemcpyAsync(permT.mutable_data_ptr(), static_cast<size_t>(bytes), hostPinned,
                                        static_cast<size_t>(bytes), ACL_MEMCPY_HOST_TO_DEVICE, stream);
        if (ret == ACL_SUCCESS)
        {
            ret = aclrtSynchronizeStream(stream);
            ok = (ret == ACL_SUCCESS);
        }
        aclrtFreeHost(hostPinned);
    }
    if (!ok)
    {
        TORCH_WARN_ONCE(
            "mace_scatter_mul_add: pinned perm upload failed, fallback to one-shot "
            "pageable memcpy (implicit stream sync expected this call)");
        const aclError ret =
            aclrtMemcpyAsync(permT.mutable_data_ptr(), static_cast<size_t>(bytes), SmPermTable().data(),
                             static_cast<size_t>(bytes), ACL_MEMCPY_HOST_TO_DEVICE, stream);
        TORCH_CHECK(ret == ACL_SUCCESS, "perm table upload failed, ret=", ret);
        aclrtSynchronizeStream(stream);
    }
    return r.permByDev.emplace(deviceId, std::move(permT)).first->second;
}

// ---------------------------------------------------------------------------
// D6：公共 launch 段（tiling/perm/flush/launch；两入口共享，防复制粘贴漂移）
//   顺序红线：fill（懒入 task queue）→ perm（首传）→ stream(true) flush（提交
//   fill 与先序 CSR 算子）→ ASC 直接 launch。flush 必须在 fill 之后（R1）。
// ---------------------------------------------------------------------------
void LaunchSmaKernel(const at::Tensor& nfC, const at::Tensor& eaC, const at::Tensor& wC, int64_t n, int64_t e,
                     const at::Tensor& out, const at::Tensor& offsetsPad, const at::Tensor& csrEPad,
                     const at::Tensor& csrSndPad, const at::TensorOptions& opts)
{
    // D5：deviceId 由 aclrtGetDevice（TLS 级、廉价）逐次取；core 数查缓存
    int32_t deviceId = -1;
    const aclError devRet = aclrtGetDevice(&deviceId);
    TORCH_CHECK(devRet == ACL_SUCCESS && deviceId >= 0, "aclrtGetDevice failed, ret=", devRet);
    const uint32_t blockNum = SmBlockNum(deviceId, n);

    // 原始 stream（不动 task queue）：tiling 槽键 + perm 首传目标流
    const aclrtStream rawStream = c10_npu::getCurrentNPUStream().stream();

    // D2.2：tiling 槽（值变更时 3×fill；fill 懒入 task queue）
    const at::Tensor tilingTensor =
        SmTilingSlot(deviceId, rawStream, blockNum, static_cast<uint32_t>(n), static_cast<uint32_t>(e), opts);
    // D2.1：perm 常驻表（首传含真同步，每进程一次；此后只读）
    const at::Tensor permTensor = SmPermDevice(deviceId, opts, rawStream);

    // D7：launch 前 flush（清空 task queue，把 fill 与 CSR 构建算子真正入队；
    //   ASC 直接 launch 不经队列，flush 红线见文件头注）
    const aclrtStream aclStream = c10_npu::getCurrentNPUStream().stream(true);

    mace_scatter_mul_add_direct(
        blockNum, nullptr, aclStream, reinterpret_cast<uint8_t*>(nfC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(eaC.mutable_data_ptr()), reinterpret_cast<uint8_t*>(wC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(offsetsPad.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(csrEPad.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(csrSndPad.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(permTensor.mutable_data_ptr()), reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        nullptr, reinterpret_cast<uint8_t*>(tilingTensor.mutable_data_ptr()));
}

// MED-2：新入口守卫集 = 原入口 launch 相关全集逐条继承（枚举见 mace_sma_wrapper_slim
// WALKTHROUGH §6 MED-2；N ≤ N_MAX / N < 2^24 为 launch-critical，漏检 = 核内窗口越界）
void SmCheckFeatsGuards(const at::Tensor& node_feats, const at::Tensor& edge_attrs, const at::Tensor& tp_weights,
                        int64_t& n, int64_t& e)
{
    TORCH_CHECK(node_feats.scalar_type() == at::kFloat, "node_feats must be FP32, got ", node_feats.scalar_type());
    TORCH_CHECK(edge_attrs.scalar_type() == at::kFloat, "edge_attrs must be FP32, got ", edge_attrs.scalar_type());
    TORCH_CHECK(tp_weights.scalar_type() == at::kFloat, "tp_weights must be FP32, got ", tp_weights.scalar_type());
    TORCH_CHECK(node_feats.dim() == 2 && node_feats.size(1) == MACE_SMA_NUM_U, "node_feats must be (N,", MACE_SMA_NUM_U,
                "), got ", node_feats.sizes());
    TORCH_CHECK(edge_attrs.dim() == 2 && edge_attrs.size(1) == MACE_SMA_NUM_L, "edge_attrs must be (E,", MACE_SMA_NUM_L,
                "), got ", edge_attrs.sizes());
    TORCH_CHECK(tp_weights.dim() == 2 && tp_weights.size(1) == MACE_SMA_W_STRIDE, "tp_weights must be (E,",
                MACE_SMA_W_STRIDE, "), got ", tp_weights.sizes());
    n = node_feats.size(0);
    e = edge_attrs.size(0);
    TORCH_CHECK(tp_weights.size(0) == e, "edge count mismatch: edge_attrs E=", e, ", tp_weights ", tp_weights.sizes());
    TORCH_CHECK(n <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                    e <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                "N/E must fit int32 (kernel CSR index type)");
    // f32 精确整数域上限（CSR 排序键以 f32 承载 receiver 值；with_csr 路径键由
    // 上游重建入口守护，此处平权继承）
    TORCH_CHECK(n < (int64_t{1} << 24), "N must be < 2^24 (f32 CSR sort key exactness), got ", n);
    // offsets 域窗口 UB 预算守护（域宽 ≤ ceil(N/48)+8，窗口 ≤ ~42KB；见 tiling.h）
    TORCH_CHECK(n <= MACE_SMA_N_MAX, "N too large for kernel offsets window, got ", n);
}

void SmCheckCsrGuards(const at::Tensor& node_feats, const at::Tensor& edge_attrs, const at::Tensor& tp_weights,
                      const at::Tensor& csr_offsets, const at::Tensor& csr_e, const at::Tensor& csr_snd, int64_t n,
                      int64_t e)
{
    TORCH_CHECK(
        csr_offsets.scalar_type() == at::kInt && csr_e.scalar_type() == at::kInt && csr_snd.scalar_type() == at::kInt,
        "CSR tensors must be int32 (mace_scatter_mul_add product contract)");
    TORCH_CHECK(csr_offsets.is_privateuseone() && csr_e.is_privateuseone() && csr_snd.is_privateuseone(),
                "CSR tensors must be on NPU");
    const int64_t dev = node_feats.get_device();
    TORCH_CHECK(node_feats.is_privateuseone() && edge_attrs.is_privateuseone() && tp_weights.is_privateuseone(),
                "all inputs must be on NPU");
    TORCH_CHECK(csr_offsets.get_device() == dev && csr_e.get_device() == dev && csr_snd.get_device() == dev &&
                    edge_attrs.get_device() == dev && tp_weights.get_device() == dev,
                "all inputs must be on the same NPU device");
    TORCH_CHECK(csr_offsets.dim() == 1 && csr_offsets.numel() == n + 1, "csr_offsets must be [N+1], got ",
                csr_offsets.sizes());
    TORCH_CHECK(csr_e.dim() == 1 && csr_e.numel() == e, "csr_e must be [E], got ", csr_e.sizes());
    TORCH_CHECK(csr_snd.dim() == 1 && csr_snd.numel() == e, "csr_snd must be [E], got ", csr_snd.sizes());
}

struct SmaCsrPads
{
    at::Tensor offPad;
    at::Tensor csrEPad;
    at::Tensor csrSndPad;
};

SmaCsrPads SmPrepareCsrPads(const at::Tensor& node_feats, const at::Tensor& csr_offsets, const at::Tensor& csr_e,
                            const at::Tensor& csr_snd, int64_t n, int64_t e, const at::TensorOptions& opts)
{
    const int64_t nOffPad = (n + 8 + 7) / 8 * 8;  // ≥ N+8，8 对齐（窗口最深读 rEnd+7）
    const int64_t ePad = (e + 7) / 8 * 8;         // ≥ E，8 对齐（尾块越界 ≤7 槽）
    const int64_t dev = node_feats.get_device();
    const auto storageOk = [&dev](const at::Tensor& t, int64_t needElems)
    {
        // 非连续视图即使底储足够也必须物化，不能把 packed 基址误当作视图逻辑值。
        return t.is_contiguous() && t.storage_offset() == 0 &&
               static_cast<int64_t>(t.storage().nbytes()) >= needElems * 4 && t.get_device() == dev;
    };
    if (storageOk(csr_offsets, nOffPad) && storageOk(csr_e, ePad) && storageOk(csr_snd, ePad))
    {
        return {csr_offsets, csr_e, csr_snd};
    }

    // 物化 padded 拷贝；padding 槽只保证对齐读安全，不作为有效 CSR 值消费。
    SmaCsrPads pads;
    pads.offPad = at::zeros({nOffPad}, opts.dtype(at::kInt));
    pads.offPad.narrow(0, 0, n + 1).copy_(csr_offsets);
    pads.csrEPad = at::zeros({ePad}, opts.dtype(at::kInt));
    pads.csrEPad.narrow(0, 0, e).copy_(csr_e);
    pads.csrSndPad = at::zeros({ePad}, opts.dtype(at::kInt));
    pads.csrSndPad.narrow(0, 0, e).copy_(csr_snd);
    return pads;
}

}  // namespace

// ---------------------------------------------------------------------------
// 原入口（C4：schema/守卫/早退/返回契约不变；内部升级 D2/D5/D6/D7 后输出与
// 升级前逐位一致——同 kernel、同 tiling/perm 字节，M1 gate 50 连调对拍实证）
// ---------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mace_scatter_mul_add_torch(const at::Tensor& node_feats,
                                                                                      const at::Tensor& edge_attrs,
                                                                                      const at::Tensor& tp_weights,
                                                                                      const at::Tensor& edge_index)
{
    // ---------------- 输入校验（fail-loud；形状常量守护 = MACE-OFF23_small 锁定） ----------------
    int64_t n = 0;
    int64_t e = 0;
    SmCheckFeatsGuards(node_feats, edge_attrs, tp_weights, n, e);
    TORCH_CHECK(edge_index.dim() == 2 && edge_index.size(0) == 2, "edge_index must be (2,E), got ", edge_index.sizes());
    const bool idxI64 = edge_index.scalar_type() == at::kLong;
    TORCH_CHECK(idxI64 || edge_index.scalar_type() == at::kInt, "edge_index dtype must be int64 or int32, got ",
                edge_index.scalar_type());
    TORCH_CHECK(edge_index.size(1) == e, "edge count mismatch: edge_index E=", edge_index.size(1),
                ", edge_attrs E=", e);
    TORCH_CHECK(node_feats.is_privateuseone() && edge_attrs.is_privateuseone() && tp_weights.is_privateuseone() &&
                    edge_index.is_privateuseone(),
                "all inputs must be on NPU");
    const int64_t dev = node_feats.get_device();
    TORCH_CHECK(edge_attrs.get_device() == dev && tp_weights.get_device() == dev && edge_index.get_device() == dev,
                "all inputs must be on the same NPU device");

    auto opts = node_feats.options();
    // ---------------- 边界早退（不 launch） ----------------
    if (n == 0 || e == 0)
    {
        auto out = at::zeros({n, MACE_SMA_OUT_DIM}, opts);
        auto offsets = at::zeros({n + 1}, opts.dtype(at::kInt));
        auto csrE0 = at::empty({e}, opts.dtype(at::kInt));
        auto csrSnd0 = at::empty({e}, opts.dtype(at::kInt));
        return {out, offsets, csrE0, csrSnd0};
    }

    // ---------------- 非连续兜底（fuzz 含转置视图输入；物化拷贝） ----------------
    at::Tensor nfC = node_feats.is_contiguous() ? node_feats : node_feats.contiguous();
    at::Tensor eaC = edge_attrs.is_contiguous() ? edge_attrs : edge_attrs.contiguous();
    at::Tensor wC = tp_weights.is_contiguous() ? tp_weights : tp_weights.contiguous();
    at::Tensor eiC = edge_index.is_contiguous() ? edge_index : edge_index.contiguous();

    // （D7：原 CSR 构建前的第一处 flush 已移除——任务队列 FIFO 保证 CSR 算子与
    //   模型懒入队算子的相对流序，launch 前的单次 flush 已覆盖全部先序任务；
    //   M1 gate 以 50 连调逐位对拍实证等价，见 r5_capture pre/post。）

    // ---------------- CSR 构建（host 侧 device 算子，同 stream，零 D2H） ----------------
    //   段序 = 边 id 升序（stable sort）；offsets = receiver 计数排前缀（searchsorted left）。
    //   ★ 对齐 padding 契约: offsets/csr_e/csr_snd 底层张量按 8 元素（32B）网格取整分配
    //     （kernel 的 MTE2 对齐块读全在张量声明范围内），对 Python 层返回 narrow 视图履约。
    //     offsets 侧 kernel 窗口最深读到 rEnd+7（末核 rEnd=N）→ 按 alignUp(N+8, 8) padding；
    //     > N 的 padding 边界经 searchsorted 自然取 E（哨兵段，kernel 不消费）。
    const int64_t nOffPad = (n + 8 + 7) / 8 * 8;  // ≥ N+8，8 对齐
    at::Tensor rcvF = eiC.select(0, 1).to(at::kFloat);
    at::Tensor sortedRcv;
    at::Tensor perm;
    std::tie(sortedRcv, perm) = at::sort(rcvF, /*stable=*/true, /*dim=*/0, /*descending=*/false);
    at::Tensor bnd = at::arange(nOffPad, rcvF.options());
    at::Tensor offsetsPad = at::searchsorted(sortedRcv, bnd, /*out_int32=*/true, /*right=*/false);
    at::Tensor offsets = offsetsPad.narrow(0, 0, n + 1);
    const int64_t ePad = (e + 7) / 8 * 8;  // ≥ E，8 对齐
    at::Tensor csrEPad = at::zeros({ePad}, opts.dtype(at::kInt));
    csrEPad.narrow(0, 0, e).copy_(perm);  // i64 → i32
    at::Tensor csrSndPad = at::zeros({ePad}, opts.dtype(at::kInt));
    csrSndPad.narrow(0, 0, e).copy_(eiC.select(0, 0).index_select(0, perm));
    at::Tensor csrE = csrEPad.narrow(0, 0, e);
    at::Tensor csrSnd = csrSndPad.narrow(0, 0, e);

    // ---------------- K2 launch（OutputOwner 前向累加） ----------------
    auto out = at::empty({n, MACE_SMA_OUT_DIM}, opts);  // kernel 全行写出
    LaunchSmaKernel(nfC, eaC, wC, n, e, out, offsetsPad, csrEPad, csrSndPad, opts);

    return {out, offsets, csrE, csrSnd};
}

// ---------------------------------------------------------------------------
// 新入口（D3，DESIGN C5）：带 CSR 三元组直入（必填；跳过 CSR 重建）。
//   CSR 守卫 = sma_bwd 契约镜像 + MED-1 is_contiguous（strided dim-1 视图走物化
//   分支，不得静默读 packed 基址）；storage padding 不满足 → 物化 padded 拷贝
//   并回显（回显契约 = 值等价的 padded-conformant 形态，供 ctx.csr / sma_bwd 复用）。
// ---------------------------------------------------------------------------
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mace_scatter_mul_add_with_csr_torch(
    const at::Tensor& node_feats, const at::Tensor& edge_attrs, const at::Tensor& tp_weights,
    const at::Tensor& csr_offsets, const at::Tensor& csr_e, const at::Tensor& csr_snd)
{
    int64_t n = 0;
    int64_t e = 0;
    SmCheckFeatsGuards(node_feats, edge_attrs, tp_weights, n, e);
    SmCheckCsrGuards(node_feats, edge_attrs, tp_weights, csr_offsets, csr_e, csr_snd, n, e);

    auto opts = node_feats.options();
    if (n == 0 || e == 0)
    {
        auto out = at::zeros({n, MACE_SMA_OUT_DIM}, opts);
        return {out, csr_offsets, csr_e, csr_snd};
    }

    SmaCsrPads pads = SmPrepareCsrPads(node_feats, csr_offsets, csr_e, csr_snd, n, e, opts);
    // 回显 CSR 使用值等价的 narrow 视图，底层 padded 张量保持到 launch 完成。
    at::Tensor offsets = pads.offPad.narrow(0, 0, n + 1);
    at::Tensor csrERet = pads.csrEPad.narrow(0, 0, e);
    at::Tensor csrSndRet = pads.csrSndPad.narrow(0, 0, e);

    at::Tensor nfC = node_feats.is_contiguous() ? node_feats : node_feats.contiguous();
    at::Tensor eaC = edge_attrs.is_contiguous() ? edge_attrs : edge_attrs.contiguous();
    at::Tensor wC = tp_weights.is_contiguous() ? tp_weights : tp_weights.contiguous();
    auto out = at::empty({n, MACE_SMA_OUT_DIM}, opts);  // kernel 全行写出
    LaunchSmaKernel(nfC, eaC, wC, n, e, out, pads.offPad, pads.csrEPad, pads.csrSndPad, opts);
    return {out, offsets, csrERet, csrSndRet};
}

}  // namespace ascend_kernel
