# MCC 性能测试修改状态

## 目标

- 在 `00/MCC` 中新增基于 `task_point_dataset_200.h5` 的批量性能测试。
- 使用 TRAC-IK 求 IK，Pilz `PTP` 做路径规划。
- 记录每段执行时间与自碰撞标志，并按 sample 汇总 CSV。
- 新增 `model_92.pt` edge collision 过滤版本：模型判碰则重新 TRAC-IK 找解。

## 已实现

- `mcc_performance/pilz_summary_performance_node.py`
  - 默认 `num_sample=50`、`num_points=20`。
  - TRAC-IK 求解，Pilz `PTP` 执行。
  - 新增 `mode`：`simple` 保持单 IK + 单 Pilz；`retry` 在 Pilz 失败后重找 IK 并重规划；`nearest` 先收集最多 100 个 IK 解，用梯形关节时间排序后依次 Pilz。
  - 碰撞不报错，只记录 `ik_col`、`path_col`、`segment_collision`。
  - `path_col` 优先使用 MoveIt PlanningScene 的 `is_path_valid` 检查 Pilz 返回的原始 RobotTrajectory；API 不可用时才回退到旧的 waypoint 插值自碰撞检查。
  - 输出 summary CSV 和可选 segment 明细 CSV，记录段计算耗时、规划尝试数、总重规划次数、出现重规划的段数、失败/成功段数、找解耗时和成功段执行时间统计。

- `scripts/batch_mcc_performance.py`
  - `execution_time_summary.csv` 改为每个指标一行、每个 sample 一列。
  - 每个 sample 跑完或复用已有 CSV 后立即刷新 `total_replan_count`、`replan_segment_count`、`failed_segment_count`、`successful_segment_count`、`total_find_time_s`、`successful_execution_time_sum_s`、`successful_execution_time_avg_s`。

- `launch/mcc_pilz_summary_performance.launch.py`
  - 新增 Pilz/PTP 性能测试 launch。
  - 默认读取 `task_point_dataset_200.h5`。

- `config/moveit_cpp_pilz.yaml`
  - 新增 Pilz 专用 MoveItCpp 配置。
  - 修复旧 OMPL 配置导致的 `Planning plugin name is empty in namespace 'ompl'` 问题。

- `mcc_performance/edge_collision_predictor.py`
  - 根据 `model_92.pt` 重建 `EdgeCollisionTransformer`。
  - 支持 checkpoint 归一化参数、阈值、CPU 推理。
  - 支持 `torch_venv_path`，默认可指向 MCC 上一级 `.venv`。

- `mcc_performance/edge_filtered_performance_node.py`
  - TRAC-IK 每次生成候选 IK 后，用 `model_92.pt` 检查 `current_q -> candidate_q`。
  - 若模型预测碰撞，则丢弃该 IK，继续换 seed 重求。
  - 找到模型预测 free 的 IK 后，再用 Pilz `PTP` 执行。
  - CSV 额外记录 `edge_rejections`、`ik_attempts`、`selected_edge_collision_probability`。

- `launch/mcc_edge_filtered_performance.launch.py`
  - 新增 MCC + edge collision 过滤版性能测试 launch。
  - 默认读取 `task_point_dataset_200.h5` 和 `model_92.pt`。

- `planning.py`
  - `JointPlanResult` 新增 `trajectory_msg`。
  - 用于执行后沿 Pilz 轨迹插值检查路径自碰撞。

- `setup.py`
  - 新增 console scripts：
    - `mcc_pilz_summary_performance`
    - `mcc_edge_filtered_performance`
  - `install_requires` 增加 `h5py`。

## 运行示例

```bash
cd /home/cao/MCC
colcon build --symlink-install --packages-select mcc_performance
source install/setup.bash
```

普通 Pilz 版本：

```bash
ros2 launch mcc_performance mcc_pilz_summary_performance.launch.py \
  num_sample:=50 \
  num_points:=20 \
  mode:=simple
```

edge collision 过滤版本：

```bash
ros2 launch mcc_performance mcc_edge_filtered_performance.launch.py \
  num_sample:=50 \
  num_points:=20 \
  edge_collision_model_path:=/home/cao/model_92.pt \
  torch_venv_path:=/home/cao/.venv
```

## 输出

- summary CSV：每个 sample 一行。
- segment CSV：每个任务点一行明细。
- 关键字段：
  - `avg_ik_time_s` / `avg_find_time_s`
  - `total_execution_time_s`
  - `total_collision_count`
  - `planning_failure_count`
  - `edge_rejection_count`
  - `segment_collision`

## 注意点

- edge 模型只筛自碰撞风险，不保证 Pilz 一定规划成功。
- `planning_failure` 表示 Pilz 没规划出有效轨迹；不等同于自碰撞。
- 若模型预测 free 但 Pilz 失败，目前记录失败并继续后续点。
- 完整 ROS/MoveIt 运行需在目标机器上重新 build 并 source。
