/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_PE_SYNC_H
#define QIJI_PE_SYNC_H

#include "kunit_pe_common.h"

namespace qiji_pe_dev {

#ifdef __DAV_C220_VEC__

struct PeRingSync {
    __aicore__ __attribute__((always_inline)) static inline void WaitVM2(int32_t sl)
    {
        switch (sl) {
            case 0:
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                break;
            case 1:
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                break;
            case 2:
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                break;
            default:
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
                break;
        }
    }

    __aicore__ __attribute__((always_inline)) static inline void SetM2V(int32_t sl)
    {
        switch (sl) {
            case 0:
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                break;
            case 1:
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                break;
            case 2:
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                break;
            default:
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
                break;
        }
    }

    __aicore__ __attribute__((always_inline)) static inline void WaitM2V(int32_t sl)
    {
        switch (sl) {
            case 0:
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                break;
            case 1:
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                break;
            case 2:
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                break;
            default:
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
                break;
        }
    }

    __aicore__ __attribute__((always_inline)) static inline void WaitM3V(int32_t sl)
    {
        switch (sl) {
            case 0:
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                break;
            case 1:
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
                break;
            case 2:
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                break;
            default:
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                break;
        }
    }

    __aicore__ __attribute__((always_inline)) static inline void SetVM2(int32_t sl)
    {
        switch (sl) {
            case 0:
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                break;
            case 1:
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                break;
            case 2:
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                break;
            default:
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
                break;
        }
    }

    __aicore__ __attribute__((always_inline)) static inline void FenceVM3(int32_t sl)
    {
        switch (sl) {
            case 0:
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                break;
            case 1:
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                break;
            case 2:
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
                break;
            default:
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
                break;
        }
    }

    __aicore__ __attribute__((always_inline)) static inline void SetM3V(int32_t sl)
    {
        switch (sl) {
            case 0:
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                break;
            case 1:
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
                break;
            case 2:
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                break;
            default:
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                break;
        }
    }
};

#endif

}

#endif
