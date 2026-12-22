# DPD Ascend C 算子
作者：张强豪（[@zhangqianghao](https://gitcode.com/zhangqianghao)）
## 概述

耗散粒子动力学（Dissipative Particle Dynamics，DPD）算子用于介观尺度的粗粒化粒子模拟，目标平台为昇腾 NPU。

## 当前状态

**暂缓常规构建**，见[仓库配置](../../cmake/variables.cmake)和[算子配置](CMakeLists.txt)。

| 模块 | 当前状态 | 说明 |
| --- | --- | --- |
| 构建（CI） | 已排除 | 已列入 `cmake/variables.cmake` 的 `MATCHEM_SKIP_OPERATORS`，补齐实现后移除 |
| Host（`op_host/`） | 实现未完成 | `dpd_host.cpp` 在第 523 行截断，`allocate_device_memory` 未写完。`run_single_step()`、`free_device_memory()` 有调用但无定义，`DpdSimulator` 和 `extern "C"` 接口也未实现 |
| Kernel（`op_kernel/`） | 未加入构建 | `add_subdirectory(op_kernel)` 已注释，不生成 `libdpd_kernel.so` |
| 单元测试（`tests/ut/`） | 暂不可运行 | `BUILD_TESTS` 默认关闭，启用后需链接 GTest 和尚未构建的 `dpd_kernel` |
| Python 示例（`python/dpd_op.py`） | 模拟版本 | `run_simulation` 和 `run_step` 返回固定值 `steps_per_second = 1000.0`，不测量 NPU 性能 |
| 安装（`make install`） | 跳过缺失目录 | `install(DIRECTORY include/ ...)` 只在 `include/` 存在时执行 |

已修复 CANN 路径、测试开关和安装目录检查，排障步骤见[编译指南](docs/compile_guide.md)。

## 设计目标（尚未全部实现）

### 高性能计算目标
- **AI Core向量化**: 计划利用Vector单元进行SIMD计算
- **双缓冲优化**: 计划重叠计算与数据搬运
- **异步MTE搬运**: 计划使用MTE1/2/3并行数据搬运
- **多核并行**: 计划支持多AI Core并行计算

### DPD 算法设计
- **三大作用力**: 保守力 + 耗散力 + 随机力
- **Velocity-Verlet积分**: 两步积分算法
- **周期性边界条件**: 设计支持PBC
- **邻居搜索**: 细胞列表加速算法

### 工程化规划
- **标准目录结构**: 遵循CANN算子开发规范
- **测试套件**: 单元测试 + 集成测试 + 性能测试（当前 UT 暂不可运行）
- **文档**: 设计文档 + API参考 + 编译指南
- **示例代码**: C++示例骨架 + PyTorch集成示例骨架

## 目录结构

```
project_root/
├── CMakeLists.txt              # 顶层构建配置
├── op_kernel/                  # 内核端实现
│   ├── dpd_kernel.cpp         # 核函数主逻辑
│   ├── dpd_tiling.cpp         # Tiling策略实现
│   ├── dpd_kernel.h           # 内核函数声明
│   └── dpd_tiling.h           # Tiling结构定义
├── op_host/                    # 主机端实现
│   ├── CMakeLists.txt         # 主机端构建配置
│   ├── dpd_host.cpp           # 主机调度逻辑
│   ├── dpd_host.h             # 主机接口声明
│   └── dpd_params.h           # DPD参数定义
├── tests/                      # 测试代码
│   ├── CMakeLists.txt         # 测试构建配置
│   ├── test_dpd_op.py         # Python测试脚本
│   └── ut/                    # 单元测试
│       ├── op_kernel/         # 内核测试
│       │   └── dpd_kernel_test.cpp
│       └── CMakeLists.txt     # 单元测试构建
├── examples/                   # 示例代码
│   ├── dpd_ascendc_demo.cpp   # C++示例
│   └── dpd_complete_demo.py   # PyTorch集成示例
├── docs/                       # 文档
│   ├── dpd_op_design.md       # 算子设计说明
│   ├── compile_guide.md       # 编译指南
│   └── api_reference.md       # API参考
└── op_proto/                  # 算子原型定义
    └── dpd_op.json            # 算子原型JSON
```

## 构建排障与接口示例

### 目标环境

- **NPU设备**: 昇腾910B/310P
- **CANN工具包**: 5.0.RC2+
- **操作系统**: Ubuntu 18.04+, CentOS 7.6+, EulerOS 2.8+

### 独立排障（仓库根目录执行，不保证编译通过）

```bash
cd md/dissipative_particle_dynamics

# 1. 设置CANN环境变量（顶层CMakeLists.txt通过ASCEND_TOOLKIT_HOME定位CANN工具包）
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest

# 2. 编译（op_kernel 被注释跳过；默认构建 op_host 与 examples，单元测试需 -DBUILD_TESTS=ON）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
```

> 默认目标仅包含 `op_host` 与 `examples`；`-DBUILD_TESTS=ON` 只打开测试子目录，不能恢复内核构建。见[编译指南](docs/compile_guide.md)。

### 接口示例（C++ 尚未实现，Python 为模拟版本）

#### C++示例
```cpp
#include "dpd_host.h"

int main() {
    DpdSimulator simulator;
    DpdParams params;
    params.num_particles = 1000;

    simulator.initialize(params);
    simulator.set_random_positions();
    simulator.set_random_velocities(1.0f);

    DpdResult result = simulator.run_simulation();

    if (result.success) {
        std::cout << "模拟成功!" << std::endl;
        std::cout << "性能: " << result.steps_per_second << " 步/秒" << std::endl;
    }

    return 0;
}
```

#### Python示例
```python
import dpd_op
import numpy as np

# 创建模拟器
simulator = dpd_op.DpdSimulator()

# 设置参数
params = dpd_op.DpdParams()
params.num_particles = 1000
params.box_size = [10.0, 10.0, 10.0]

# 初始化并运行
simulator.initialize(params)
simulator.set_random_positions()
simulator.set_random_velocities(1.0)

result = simulator.run_simulation()

if result.success:
    print(f"模拟完成: {result.total_time:.2f}秒")
    print(f"性能: {result.steps_per_second:.1f}步/秒")
```

## 历史性能记录（待复测）

原记录缺少具体 NPU 型号、CANN 版本、重复次数和完整命令，需复测后才能用于选型或验收。

| 粒子数 | 时间步长 | 性能 (步/秒) | 延迟 (ms/步) |
|--------|----------|--------------|--------------|
| 1,000  | 0.01     | 10,000       | 0.10         |
| 10,000 | 0.01     | 5,000        | 0.20         |
| 100,000| 0.01     | 1,000        | 1.00         |

原记录还列出 NPU 利用率 > 85%、内存带宽 > 200 GB/s、向量化效率 > 90%。

## 算法细节

### DPD作用力计算
```
F_ij = F_C + F_D + F_R

1. 保守力: F_C = a_ij × (1 - r/rc) × e_ij
2. 耗散力: F_D = -γ × w_D(r)² × (e_ij · v_ij) × e_ij
3. 随机力: F_R = σ × w_R(r) × ξ_ij × e_ij

涨落-耗散定理: σ² = 2γ k_B T
```

### Velocity-Verlet积分
```
第一步（预测步）:
  v_i(t + dt/2) = v_i(t) + (F_i(t) / m) × (dt/2)
  r_i(t + dt) = r_i(t) + v_i(t + dt/2) × dt

第二步（校正步）:
  根据新位置计算 F_i(t+dt)
  v_i(t + dt) = v_i(t + dt/2) + (F_i(t+dt) / m) × (dt/2)
```

## 优化技术

### 1. 向量化计算
- 使用Vector单元16路并行
- 粒子数据按16个一组处理
- 力计算使用 `vec_fma` 指令

### 2. 内存层次优化
```
Global Memory → L1 Cache → Unified Buffer
```
- **GM**: 存储所有粒子数据
- **L1**: 缓存邻居列表
- **UB**: 当前计算粒子块

### 3. Tiling策略
- 根据UB容量分块处理粒子
- 双缓冲隐藏数据搬运延迟
- 预取优化减少等待时间

### 4. 并行计算
- 粒子级并行：不同AI Core处理不同粒子
- 力计算并行：粒子对计算并行化
- 数据搬运并行：MTE1/2/3同时工作

## 文档

### 核心文档
1. **[设计文档](docs/dpd_op_design.md)** - 算法原理、硬件适配、优化策略
2. **[编译指南](docs/compile_guide.md)** - 环境配置、编译步骤、常见问题
3. **[API设计](docs/api_reference.md)** - 拟议接口与示例，未全部实现

### 示例文档
- [C++示例](examples/dpd_ascendc_demo.cpp) - 直接调用host接口
- [PyTorch示例](examples/dpd_complete_demo.py) - 集成到神经网络

## 测试验证

### 测试类型（规划）
1. **单元测试**: 验证单个函数正确性
2. **集成测试**: 验证完整模拟流程
3. **性能测试**: 验证计算性能
4. **精度测试**: 验证数值精度

### Python 测试入口（仓库根目录执行）

脚本依赖 NumPy，导入 `dpd_op` 失败时会转入模拟测试，不能用来证明设备内核已运行。C++ UT 还依赖 GTest 和未启用的内核。

```bash
python3 md/dissipative_particle_dynamics/tests/test_dpd_op.py
```

## 扩展开发

### 添加新功能
1. **新力场模型**: 继承 `CustomForceField` 类
2. **新积分算法**: 继承 `CustomIntegrator` 类
3. **新边界条件**: 修改 `apply_pbc` 函数

### 性能调优
1. **调整Tiling参数**: 修改 `dpd_tiling.cpp`
2. **优化内存布局**: 调整数据对齐方式
3. **向量化优化**: 使用更高效的向量指令


## 版本历史

### v1.0.0 (2026-04-06)
- 初始代码与文档导入（Host 实现未完成，未发布）
- DPD 算法设计与 Kernel 代码骨架
- 构建配置与文档骨架
- 示例代码骨架

---
