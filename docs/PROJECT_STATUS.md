# 项目进度

更新日期：2026-12-10

## 当前进度

`main` 已同步 `origin/main`，没有待合并的更新。最新 GPU 记录是 2026-10-04 的 M1/M2 两轮小试：两臂各完成两次 actor 与 critic 更新及 Train 评估，72/72 条轨迹完整。M2 平均净收益在 greedy 和 sampled 评估中略高于 M1。实验使用单 seed 和 Train 窗口，没有评估独立 SFT 策略、A1 或正式 Valid/Test。完整报告见 [GPU 交接报告](2026-10-04_M2_GPU_HANDOFF_PILOT.md)，结果快照见[证据目录](results/2026-10-04-backup/README.md)。

当前代码实现 terminal-only A2 和 M1/M2 screening；正式五臂比较尚未完成，Final OOS 仍关闭。模型权重、optimizer 状态、原始数据和完整 rollout 不在 Git 中。

## 下一步

按[四轮共同拒单罚计划](2026-09-17_M2_COMMON_VALIDITY_PENALTY_PLAN.md)准备后续对照。2026-10-04 报告记录该实验尚未启动。比较中保留共同 SFT baseline 和 Train-only 评估边界。
