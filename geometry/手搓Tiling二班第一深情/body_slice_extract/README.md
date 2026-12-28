# BodySliceExtract

按每个样本的起点、尺寸与步长提取三维体数据切片。边界处理由 mode 和 pad_value 决定。

## 赛题与实现

- [第二届石油和化工行业人工智能创新大赛 · 算子赛道](https://cannjudge.cn/public/mat-chem-sim-pred) · 第 01 题 · `P3033`
- 队伍：手搓Tiling二班第一深情
- [终榜提交 #1797217](https://cannjudge.cn/public/mat-chem-sim-pred/bodysliceextract/submission/6b15354e85ad43bbe0f943ce)。本目录收录赛后整理版，文件开头补充了社区许可声明。
- 参赛接口：`kernel.asc` 中的 `run_kernel`。参数顺序、数据类型和输出缓冲区约定见对应赛题的 `main.asc`。

## 复现

从该题的 CANNJudge 模板中取得 `main.asc`、`CMakeLists.txt`、`sample.py`、`reference.py`、`requirements.txt` 和 `run.sh`。将本目录的 `kernel.asc` 放到模板根目录，替换同名文件。

在已加载 CANN 环境的 Ascend 910B4 上进入模板目录，运行以下命令。脚本编译内核、生成样例并对照 `reference.py` 校验结果。

```bash
python3 -m pip install -r requirements.txt
bash run.sh npu
```

团队在 Ascend 910B4、CANN 9.2.0、`dav-2201` 环境下记录的整理版样例结果为通过。去除文件头的许可注释后，归档源码的 SHA-256 为 `c7982192e54af1cb3c5bf2d951da8e7b4df0b4f03fc0d5783b9187a4d946e9cc`。
