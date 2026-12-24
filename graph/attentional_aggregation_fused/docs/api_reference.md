<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under the CANN Open Software License Agreement Version 2.0.
-->

# API Reference

## Host API

~~~
uint64_t aclnnAttentionalAggregationFusedGetWorkspaceSize(
    int64_t nodes, int64_t graphs, int64_t channels);

int32_t aclnnAttentionalAggregationFused(
    void* graphPtr, void* features, void* gates, void* output,
    int64_t nodes, int64_t graphs, int64_t channels,
    void* workspace, uint64_t workspaceSize, void* stream);
~~~

## Tensors

| Tensor | Dtype | Shape | Meaning |
|---|---|---|---|
| graphPtr | int32 | [G + 1] | CSR graph offsets |
| features | float32 | [N, C] | Node features |
| gates | float32 | [N] | Scalar gate logits from the native gate MLP |
| pooled | float32 | [G, C] | Per-graph pooled features |

The caller passes device pointers and explicit dimensions. The required logical
shapes are graphPtr [G + 1], features [N, C], gates [N], and output [G, C].
Offsets must be nondecreasing, with graphPtr[0] = 0 and graphPtr[G] = N.
Equal adjacent offsets yield an all-zero row. The batch must have at least one node.

## Errors and Dispatch

The host API returns ACL_ERROR_INVALID_PARAM for null pointers, insufficient
workspace, non-positive dimensions, a channel count above 1024, or N or G + 1
above INT32_MAX. Both the direct and OPP paths allow G > N. The C ABI does not
carry tensor descriptors, so dtype and logical-shape checks are part of the
model integration. Callers must validate the offsets and finite gate values.
The PyG benchmark may still use its native fallback for empty graphs.

The current kernel uses an aligned device-resident tiling record as workspace;
GetWorkspaceSize returns its required size.
