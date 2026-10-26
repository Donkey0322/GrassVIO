# `make_report_figs.py` 说明

这个脚本只做一件事：生成报告里的 **Fig. 4 —— IMU 运动 vs 视觉运动的对比图**，
输出到 `docs/fig4_imu_vs_vo.png`。

## 为什么只有 Fig. 4

其余三张图（pipeline、真实样本上的 IMU 运动输出、重力补偿）是方法说明图和结果图，
数据固定、已经出图，不需要脚本反复重跑。Fig. 4 是 IMU 与视觉的交叉验证，视觉那一侧
后续要换成 Jinming 的真实 visual motion，所以把脚本收敛到只负责这张图，方便交接。

## 运行

用系统 Python（带 numpy / OpenCV / matplotlib，`C:\Python314\python.exe`）：

```powershell
python scripts\make_report_figs.py
python scripts\make_report_figs.py --dataset dataset\20260926_155419 --out docs\fig4_imu_vs_vo.png
```

前置条件：目标录制目录里已经有 `imu_motion.csv`。它由 IMU 包生成：

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m imu dataset\20260926_155419 --method basic --out dataset\20260926_155419\imu_motion.csv
```

## 脚本做了什么

1. 读 `imu_motion.csv`，逐对取 IMU 的 `R10, t10`。
2. 用 `imu.calibration.motion_imu_to_color` 把 IMU 结果从 IMU 系转到 color 系
   （同时校正约 3 cm 的杠杆臂）。
3. 对每一对相邻帧，用视觉方法估计 `R10, t10`（见下）。
4. 画 2×2 四面板：旋转模长、平移模长、旋转残差、平移残差，并打印中位残差。

跳过 `gyro_samples == 0` 或 `accel_samples == 0` 的帧对：录制刚开始时 IMU 流比
第一帧 RGB 晚约几十毫秒，第一对没有 IMU 样本，积分结果不可靠。

## 视觉侧（`_visual_motion`）

当前是本地占位实现：ORB 匹配 + Lowe ratio 0.8 → 用第一帧深度把匹配点反投影到 3D →
`solvePnPRansac` 解 `R10, t10`。约定与 IMU 一致：`P1 = R10 P0 + t10`，`t10` 在
frame 1，color 系。

**接 Jinming 的 visual motion 时**，把 `fig4()` 里的 `_visual_motion(recording,
pair_index, pair_index + 1)` 换成读他输出的逐对 `(R10, t10)` CSV 即可。只需保证：

- 每一行对应同一帧对（pair index 对齐）；
- 是 color 系、`P1 = R10 P0 + t10` 约定；
- `t10` 单位是米。

## 输出

- `docs/fig4_imu_vs_vo.png`
- 终端打印：成功出位姿的帧对数、旋转残差中位（deg）、平移残差中位（m）。

## 常量和标定

- `COLOR_K`：color 内参（来自 `.idea/document/camera/d455f_calibration.txt`）。
- `DEPTH_SCALE = 0.001`：mono16 深度单位换算米。
- IMU 侧的外参由 `src/imu/calibration.py` 提供，脚本直接 import。
