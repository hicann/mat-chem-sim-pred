# GAFF2 — 力场计算

**类型**: NPU AIV Kernel | **依赖**: 无第三方库；仓库当前缺少 `gaff2_types.h` | **编译**: 补齐 `gaff2_types.h` 后可独立编译

## 功能

实现 GAFF2 (General AMBER Force Field 2) 全部5项势能：
- 键伸缩 (Bond Stretch)
- 键角弯曲 (Angle Bend)
- 二面角扭转 (Dihedral Torsion)
- Lennard-Jones 12-6
- 库仑静电 (Coulomb)

## 文件结构

```
gaff2/
├── README.md            # 本文件
├── CMakeLists.txt       # 独立编译配置 (含CANN引导)
├── op_kernel/           # Ascend C NPU kernel
│   ├── gaff2_force.cpp / .h  # 单tile全遍历力计算
│   ├── gaff2_bonded.h        # 键/角/二面角计算
│   └── gaff2_math.h          # 无 math.h 的数学函数实现
├── op_host/             # Host端封装
│   ├── gaff2_host.h / .cpp   # Kernel启动 + 数据管理
│   ├── gaff2_def.cpp         # 算子原型与参数定义
│   └── gen_inc.py            # kernel .so → .inc 转换
├── docs/algorithm.md    # 算法详解 (公式 + 精度)
└── examples/README.md   # 使用示例
```

## 独立编译（补齐 `gaff2_types.h` 后）

```bash
cd md/gaff2 && mkdir build && cd build
cmake .. -DASCEND_CANN_PACKAGE_PATH=/path/to/cann
make -j4
# → libgaff2_force_host.a + libgaff2_force_kernel.so
```

## 快速使用

以下示例对应 `op_host/gaff2_host.h` 的真实接口；坐标/盒子/截断单位均为 nm，能量单位为 kJ/mol。

```cpp
#include "gaff2_host.h"

// 1. 初始化：原子数、原子类型数、键/角/二面角数、盒子尺寸、非键截断
GAFF2Host host;
int32_t ret = host.Initialize(n_atoms, n_types, n_bonds, n_angles, n_dihedrals,
                              /*box_size=*/5.0f, /*cutoff=*/1.4f);
if (ret != 0) { /* 处理初始化失败 */ }

// 2. 上传坐标、类型、拓扑与力场参数
host.SetCoordinates(coords);          // float[n_atoms * 3]
host.SetAtomTypes(atom_types);        // int32_t[n_atoms]
host.UploadBonds(bonds, n_bonds);     // int32_t[n_bonds * 6]
host.UploadAngles(angles, n_angles);
host.UploadDihedrals(dihedrals, n_dihedrals);
host.UploadTypeParams(type_params, n_types);
host.UploadBondParams(bond_params, n_bond_types);
host.UploadAngleParams(angle_params, n_angle_types);
host.UploadDihedralParams(dihedral_params, n_dihedral_types);

// 3. 计算并取回结果
float total_energy = host.ComputeForces();
const float* forces = host.GetForces();   // float[n_atoms * 3]

// 4. 清理
host.Finalize();
```

> 说明：`gaff2_host.h` 与 kernel 仍引用 `gaff2_types.h`，该头文件当前尚未入库；补齐前本算子无法独立编译。
>
> 类型数由 `Upload*Params` 的 `count` 参数自动推导并触发设备缓冲区扩容。不要在 `Upload*Params` 之前调用 `SetNBondTypes` / `SetNAngleTypes` / `SetNDihedralTypes` 抬高计数，否则会绕过 `Upload*Params` 的扩容判断，造成设备参数缓冲区越界写。

## 关键约束

- 力约定: F = -∇E (GROMACS兼容)
- PBC最小镜像内联处理
- 1-4对缩放: LJ×0.5, Coulomb×0.83333
- NPU精度: 数学函数误差 < 1×10⁻⁷

## 参考

算法详情: `docs/algorithm.md`
