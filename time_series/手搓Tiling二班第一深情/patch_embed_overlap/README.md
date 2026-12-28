# PatchEmbedOverlap

按 patch_len 和 stride 切分序列，允许相邻片段重叠，并按 pad 参数处理边界。

## 赛题与实现

- [第二届石油和化工行业人工智能创新大赛 · 算子赛道](https://cannjudge.cn/public/mat-chem-sim-pred) · 第 08 题 · `P3031`
- 队伍：手搓Tiling二班第一深情
- [终榜提交 #1840636](https://cannjudge.cn/public/mat-chem-sim-pred/patchembedoverlap/submission/6b17975585ad43bbe01a916e)。本目录收录赛后整理版，文件开头补充了社区许可声明。
- 参赛接口：`kernel.asc` 中的 `run_kernel`。参数顺序、数据类型和输出缓冲区约定见对应赛题的 `main.asc`。

## 复现

从该题的 CANNJudge 模板中取得 `main.asc`、`CMakeLists.txt`、`sample.py`、`reference.py`、`requirements.txt` 和 `run.sh`。将本目录的 `kernel.asc` 放到模板根目录，替换同名文件。

在已加载 CANN 环境的 Ascend 910B4 上进入模板目录，运行以下命令。脚本编译内核、生成样例并对照 `reference.py` 校验结果。

```bash
python3 -m pip install -r requirements.txt
bash run.sh npu
```

团队在 Ascend 910B4、CANN 9.2.0、`dav-2201` 环境下记录的整理版样例结果为通过。去除文件头的许可注释后，归档源码的 SHA-256 为 `24eebb0ed52a4e98bac988ecb3049b4c8a8856a9f22bbb42aa4f33392617ee5d`。
