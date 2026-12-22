# SHAKE — 键长约束

**暂缓常规构建**：Host 与 NPU Kernel 均引用尚未入库的 `shake_types.h`。[示例](examples/README.md) 未注册为测试目标，性能数据仅供历史参考。

## 功能

迭代键长约束算法，固定含氢键长（如C-H, O-H）:
- 对每对约束原子施加位置修正
- 迭代至所有约束满足容差（`ShakeHost` 默认 1×10⁻¹⁰ nm²，注意是键长平方误差）
- 与 Velocity Verlet 配合使用（先积分 → 后约束）

## 文件结构

```
shake/
├── README.md
├── CMakeLists.txt
├── op_kernel/
│   ├── shake.cpp       # NPU迭代kernel
│   └── shake_kernel.h
├── op_host/
│   ├── shake_host.h/.cpp  # Host端 + 收敛检查
│   └── shake.h            # CPU参考实现 (header-only)
└── docs/algorithm.md
```

## 独立排障（补齐头文件并配置 CANN 后，在仓库根目录尝试）

```bash
cmake -S md/shake -B md/shake/build -DASCEND_CANN_PACKAGE_PATH="$ASCEND_TOOLKIT_HOME"
cmake --build md/shake/build -j2
```

## 快速使用

`ShakeHost` 复用调用方已创建的 ACL context/stream；坐标与目标键长单位为 nm。

```cpp
#include "shake_host.h"

ShakeHost shake;

// 1. 初始化：原子数、1/m 数组（nullptr 表示全部按 1.0 处理）、ACL context/stream
int32_t ret = shake.Initialize(n_atoms, inv_masses, context, stream,
                               /*device_id=*/0,
                               /*tolerance=*/1e-10f,   // nm²
                               /*max_iterations=*/100);
if (ret != 0) { /* 处理初始化失败 */ }

// 2. 设置约束：0-indexed 原子对、目标键长、时间步
shake.SetConstraints(n_constraints, constraint_pairs, target_lengths, /*dt=*/0.001f);

// 3. 对 Host 端坐标施加约束；返回迭代次数（负数表示未收敛）
int32_t iters = shake.Apply(coords);   // float[n_atoms * 3]，原地修改，单位 nm
```

## 参考

算法详情: `docs/algorithm.md`
