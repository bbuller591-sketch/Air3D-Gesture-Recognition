# USTC 深度学习实践课程大作业（2026）

**项目名称：** 基于手部关键点时序建模的严格因果实时连续手势识别与三维交互系统
**公开仓库：** https://github.com/bbuller591-sketch/Air3D-Gesture-Recognition
**单位：** 中国科学技术大学

## 项目简介

本项目面向免接触式三维交互，构建从单目 RGB 视频到连续手势事件的严格因果在线识别系统。系统以 MediaPipe Hands 提取的 21 点手部关键点为视觉输入，通过 169 维因果运动学特征、短时漏检保持、退化模拟增强和双语义事件门控，将逐帧时序预测转化为稳定的交互命令。项目比较 Causal TCN、GRU、LSTM、ST-GCN、Transformer 和 Conformer 六类因果骨干，并实现浏览器端 ONNX 推理和 Air-3D Inspector 演示页面。

## 主要结果

官方 subject-disjoint test52（52 个视频、13 名未见受试者）的既有结果如下。官方 test52 已封存；本次补充的随机种子实验只使用 val7，没有重新运行 test52。

| 模型 | Micro F1 | 2025 HandS LA13 | 原始 2020 LA13 | 单线程 CPU p50 |
|---|---:|---:|---:|---:|
| M1-GRU（三个随机种子） | 71.04 ± 0.36% | 64.14 ± 1.42% | 63.02 ± 1.52% | 5.60 ms |
| M1-TCN（三个随机种子） | 70.06 ± 1.28% | 62.01 ± 3.30% | 59.13 ± 3.76% | 约 1.10 ms |
| 复现的官方 ResNeXt-101 RGB | 见实验结果 JSON | — | 22.42% | 2,383 ms 事件延迟 |

2020 原始标注与 2025 IPN HandS 标注分别报告，不混为同一 ground truth。

六种骨干共享 M1 训练方案（退化增强与训练期 Carry），推理时启用 Carry 和 DualGate。M0-TCN 是原训练配置的基线。浏览器部署 M1-TCN。

### 六种架构的三种子验证结果

六种骨干在 val7 上的三随机种子汇总（seed 42/123/2026，严格事件匹配 tol=0）见：

- experiments/v2_causal_3d_2026_12/export/val7_multiseed_summary.json
- experiments/v2_causal_3d_2026_12/supplement_multiseed_2026_12_16/

补充结果包括 Micro F1、Core-9 Macro F1、LA14、LA9、FP/min 和事件中位延迟，均为均值 ± 样本标准差。为补齐 LSTM、Transformer、Conformer 和 ST-GCN 的三个种子而追加的 seed-123/2026 运行仅评估 val7。补充文件只包含结果 JSON，不包含训练 checkpoint。

## 仓库结构

- src/：时序模型与在线可靠性门控实现。
- scripts/：数据审计、序列生成、训练、推理、评估、校准和 Smoke Test 脚本。
- experiments/v2_causal_3d_2026_12/：核心实验代码、验证结果摘要、官方盲测汇总、ONNX 导出结果和三种子补充结果。
- browser_demo/air3d_live/：本地浏览器演示，包含 MediaPipe / ONNX Runtime Web 资源、TCN ONNX 模型和兔子/狐狸/熊猫 GLB 展示模型。

## 浏览器演示

在仓库根目录启动本地 HTTP 服务：

    python -m http.server 18766 --directory browser_demo

在 Chrome 或 Edge 中打开：

    http://localhost:18766/air3d_live/

等待“模型就绪”，点击“本地摄像头”并允许浏览器摄像头权限；如需控制 3D 场景，再勾选“允许手势控制 3D”。页面包含摄像头预览、21 点骨架、实时识别状态、3D 场景和同步录制。浏览器演示默认使用 M1 Causal TCN 的 ONNX 导出模型。兔子、狐狸和熊猫 GLB 仅作为交互可视化载体，不参与识别、门控或正式定量评测。

## 课程提交材料

个人课程报告及本机实操录像单独提交给课程助教。仓库提供项目代码、实验记录和浏览器演示资源。

## Smoke Test

已在 CPU 环境完成模型形状/损失 Smoke Test（LSTM、GRU、TCN）、ReliabilityGate 单元测试、JavaScript 合成关键点与门控测试，以及 headless Chromium 模拟摄像头录制测试。测试结果摘要位于 experiments/v2_causal_3d_2026_12/export/。

## 数据与可复现性边界

为控制仓库体积并尊重数据集分发条件，本发布包不包含原始 IPN Hand / IPN HandS 数据、原始 RGB 视频、个人摄像头录像或关键帧、关键点 NPZ 缓存、全量训练日志、PyTorch 训练 checkpoint 或第三方 ResNeXt-101 大型预训练权重。核心源代码、验证结果摘要、官方盲测结果 JSON、ONNX 演示模型均已包含。完整重新训练需要按官方渠道单独获取数据，并根据本地环境安装兼容的 PyTorch / MediaPipe 依赖；本仓库不是下载后即可从原始视频一键重训的数据包。 六骨干训练入口依赖原始预处理/缓存工作流（训练和验证视频清单及关键点缓存需单独准备）；本次公开包不是完整的一键端到端重训环境。当前 Smoke Test 覆盖公开运行时模型（LSTM/GRU/TCN）、可靠性门控和浏览器 Demo，不代表重新训练了全部六种骨干。

运行时依赖参考 requirements-runtime.txt。PyTorch 请根据目标机器的 CPU/CUDA 环境单独安装匹配版本。

## 隐私

本公开版本不包含个人姓名、学号、个人摄像头录像、含人脸的个人关键帧、原始数据或个人本机路径。浏览器录制 Smoke Test 使用 Chromium 模拟摄像头，测试摘要已去除设备标识；测试过程中没有将录制视频保存到公开包。

## 第三方资源

具体说明见 THIRD_PARTY_NOTICES.md。低多边形动物 GLB 模型附带 CC0 1.0 许可文本和来源 manifest；浏览器运行时还包含 MediaPipe 与 ONNX Runtime Web 资源。IPN Hand / IPN HandS 数据不随本包分发。

## 许可

本课程项目代码目前未单独指定开源许可证。第三方代码、运行时与模型资产仍分别受其上游许可约束；在作者另行添加项目许可证前，请勿将本项目整体视为 MIT 或其他开源许可证项目。
