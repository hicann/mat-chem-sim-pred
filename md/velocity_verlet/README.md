# Velocity Verlet — 时间积分

**暂缓常规构建**：Host 与三个 NPU Kernel 均引用尚未入库的 `vv_types.h`。[示例](examples/README.md) 还依赖 GAFF2，未注册为测试目标，性能数据仅供历史参考。

## 功能

标准3步Velocity Verlet积分器 + NPT扩展:
- `vv_integrate`: 半步速度更新 + 全步位置更新 (v(t+dt/2), x(t+dt))
- `vv_finish`: 力评估后全步速度完成 (v(t+dt))
- `thermo_scale`: NPT恒温/恒压速度+盒子缩放

## 文件结构

```
velocity_verlet/
├── README.md
├── CMakeLists.txt
├── op_kernel/
│   ├── vv_integrate.cpp / vv_integrate_kernel.h  # 半步+位置
│   ├── vv_finish.cpp / vv_finish_kernel.h        # 速度完成
│   └── thermo_scale.cpp / thermo_scale_kernel.h  # 恒温/恒压
├── op_host/
│   ├── vv_host.h/.cpp          # Host端统一接口
│   ├── velocity_verlet.h       # 状态结构体
│   └── gen_vv_inc.py           # kernel→header转换
└── docs/algorithm.md
```

## 独立排障（补齐头文件并配置 CANN 后，在仓库根目录尝试）

```bash
cmake -S md/velocity_verlet -B md/velocity_verlet/build -DASCEND_CANN_PACKAGE_PATH="$ASCEND_TOOLKIT_HOME"
cmake --build md/velocity_verlet/build -j2
```

## 快速使用

`VVHost` 直接复用 GAFF2 的坐标/力 GM 缓冲区；`dt` 单位为 ps，`masses` 单位为 g/mol。

```cpp
#include "vv_host.h"

VVHost vv;

// 1. 初始化：原子数、时间步、质量、自由度、共享坐标/力缓冲区
int32_t ret = vv.Initialize(n_atoms, /*dt=*/0.001, masses,
                            /*n_dof=*/3 * n_atoms - 3,
                            gaff2.GetCoordinatesDevicePtr(),
                            gaff2.GetForcesDevicePtr());
if (ret != 0) { /* 处理初始化失败 */ }

// 2. NPT 参数（恒温/恒压；NVE 可跳过）
vv.SetNPTParams(/*dt=*/0.001, T_target, P_target, tau_t, tau_p,
                collision_freq, compressibility);

// 3. 每个 MD 步按顺序调用
vv.StepIntegrate();                     // v(t+dt/2), r(t+dt)
gaff2.ComputeForces();                  // 在新坐标上重新算力
double temperature = 0.0, virial = 0.0, box = 5.0;
vv.StepFinish(&temperature, &virial, &box);
vv.StepVRescale();                      // 启用 V-rescale 时调用
vv.StepScale();                         // 应用恒温/恒压缩放
```

## 参考

算法详情: `docs/algorithm.md`
