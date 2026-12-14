# PME — 长程静电 (Particle Mesh Ewald)

**类型**: NPU AIV Kernel | **依赖**: 无（NPU 路径）；FFTW3 仅用于未纳入 CMake 构建的 CPU 参考头文件 `op_host/pme_host.h` | **编译**: 可独立编译

## 功能

Ewald求和 + PME加速的长程静电计算:
- 实空间 (短程Ewald): 直接求和，含erfc衰减
- 倒易空间 (PME): B-spline插值 + 3D FFT
- 自能修正 + 分子内排除

## 文件结构

```
pme/
├── README.md
├── CMakeLists.txt       # 可独立编译
├── op_kernel/
│   ├── pme_kernel.cpp   # PME主kernel (spread + convolution)
│   ├── pme_spread.h     # B-spline电荷涂抹
│   ├── pme_fft3d.h      # 3D FFT (NPU kernel 内实现)
│   └── ewald_*.h/cpp    # Ewald实空间
├── op_host/
│   ├── pme_host2.h/.cpp # PME Host端（NPU，纳入构建）
│   ├── pme_host.h       # CPU 参考头文件（依赖 FFTW3，未纳入构建）
│   └── ewald_host.h/.cpp # Ewald Host端
└── docs/algorithm.md
```

## 独立编译

```bash
cd md/pme && mkdir build && cd build
cmake .. -DASCEND_CANN_PACKAGE_PATH=/path/to/cann
make -j4
```

## 快速使用

以下示例对应 `op_host/pme_host2.h` 的 NPU Host 接口；坐标与盒子单位为 nm，`ewald_alpha` 单位为 nm⁻¹。

```cpp
#include "pme_host2.h"

PMEHost pme;

// 1. 初始化：原子数、盒子边长、Ewald 分裂参数、FFT 网格、B-spline order
int32_t ret = pme.Initialize(n_atoms,
                             /*box_size=*/5.0f,
                             /*ewald_alpha=*/3.0f,
                             /*mesh_dim=*/32,
                             /*spline_order=*/4);
if (ret != 0) { /* 处理初始化失败 */ }

// 2. 上传电荷与坐标
pme.SetCharges(charges, n_atoms);   // float[n_atoms]
pme.SetCoordinates(coords);         // float[n_atoms * 3]

// 3. 预计算 DFT 矩阵/影响函数，并挂接已有 GM 力缓冲区（必须）
pme.PrecomputeDFT();
pme.LinkGMForces(gaff2.GetForcesDevicePtr());  // 必须：倒易空间力累加到该 GM 缓冲区（未挂接时 ComputeForces() 直接返回 0）

// 4. 执行 spread → FFT → influence → IFFT → interpolate
float e_recip = pme.ComputeForces();
```

## 参考

算法详情: `docs/algorithm.md`
