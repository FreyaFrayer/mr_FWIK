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
  - 碰撞不报错，只记录 `ik_col`、`path_col`、`segment_collision`。
  - 输出 summary CSV 和可选 segment 明细 CSV。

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
  num_points:=20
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
