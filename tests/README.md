# tests — 全仓测试

本目录放**全仓级**测试，不放单个算子的用例；算子用例仍在各自的 `<op>/tests/`。

```text
tests/
├── ut/
│   ├── test_repo_layout.py      # 目录契约与 BASELINE（无需 CANN/NPU）
│   ├── test_package_contract.py # 算子包输入与 SOC 声明
│   └── test_reference_modes.py  # 真实 pytest 子进程验证 reference 策略（需 Bash）
└── README.md
```

## 运行

```bash
python -m pytest tests/ut -q
```

`test_repo_layout.py` 校验：

- R1 算子发现（族目录 + CMakeLists.txt）与命名唯一性；
- R2 算子目录名小写下划线；
- R3 每个算子有 README；
- R4 每个算子有 tests/；
- R5 不再检查固定 `reference/` 目录；独立基准由实际测试与人工评审验证；
- R6 仓库不跟踪构建产物；
- R7 Ascend C 算子提供 `msopgen/*.json`，PyPTO 算子满足对应契约。

已存在的缺口写在 `test_repo_layout.py` 的 `BASELINE` 中。规则是**棘轮**：缺口可以修掉，但不能新增——
给新算子豁免会被测试直接拒绝。

## 参考测试策略

`bash build.sh --reference-test <prefix>` 默认 `--reference=auto`，由 pytest 解析实际依赖。
测试可直接使用 NumPy/PyTorch、共享实现、`tests/assets/golden.py` 或内联确定性预期值。
`--reference=required` 保留旧目录契约；`--reference=off` 只关闭目录预检。所有模式都运行
选中的 pytest 测试，实际失败不会被放行。新增策略回归测试已接入 CI 的 Python reference job。
