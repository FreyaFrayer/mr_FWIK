# panda_test 自碰撞检测修改状态

## 我在做什么（目标）

已按当前需求禁用默认自碰撞筛查，并将默认执行规划器切到 Pilz。

`ctx.collision_checker` 接口仍保留，供显式开启自碰撞过滤或自碰撞惩罚时使用：

```python
Callable[[RobotState], Optional[bool]]
```

- `True`：自碰撞
- `False`：无自碰撞
- `None`：不可用或无法判断

若检测器只需要关节角，可从 `RobotState` 提取：

```python
q = np.asarray(state.get_joint_group_positions(ctx.group), dtype=float)
```

`q` 为 Panda 7 轴关节角，单位弧度，顺序为 `ctx.joint_names`。

## 当前进度（位置）

关键位置：

- `moveit_resources/panda_moveit_config/config/joint_limits.yaml`：Panda 7 轴 `min_position/max_position` 已显式设置为 URDF `safety_controller` soft limit，使 TRAC-IK/MoveIt 采样和 Pilz 执行侧使用一致的位置限位
- `future_window_ik/robot_context.py`：项目内部 joint limit 校验优先读取 URDF `safety_controller` soft limit
- `future_window_ik/robot_context.py`：自碰撞 checker 只用于显式过滤/惩罚或执行结果记录
- `future_window_ik/future_window_ik.py`：候选自碰撞过滤由 `enable_self_collision_filter` 显式控制，默认关闭
- `future_window_ik/performance_node.py`：起始构型自碰撞校验由 `enable_self_collision_filter` 显式控制，默认关闭
- `scripts/select_future_window_ik_ws3_from_database.py`：离线数据库选解已支持 `--window-size`（默认 3），CSV 动态写 `future1_id...futureN_id`；同时支持 `--planner trapezoid` 和 `--planner pilz`；Pilz 模式将规划失败或碰撞边设为 `inf`；`--validate-with-pilz` 可在 trapezoid 选解后调用 Pilz 验证实际执行时间并写 `/result_and_collision`
- `src/future_window_ik/launch/future_window_ik_select_from_database.launch.py`：新增 launch 参数 `window_size` 并透传为脚本 `--window-size`；`output_csv`/`validation_csv` 默认 `auto`，按 `ws{window_size}` 生成文件名
- `scripts/analyze_future_window_ik_ws3_orders.py`：支持可变窗口的 `future*_id` 输入和 `future*_order` 输出；`--window-size 0` 时从 CSV 自动推断
- `scripts/rank_future_window_ik_path_costs.py`：新增离线路径代价排序脚本；每个 `window_size` 滑动窗口用 DP 保留梯形速度总时间前 10 条路径，CSV 写 `sample_id,start_task_point_id,path_rank,future1_id...futureN_id`；支持 `--sample-num N` 只读取前 N 条 sample
- `scripts/generate_self_collision_ws3_dataset.py`：新增自碰撞风险数据库生成脚本；用 MoveIt + Pilz PTP 写 `/edge_collision_dataset`，再通过边级结果动态规划聚合 `/candidate_collision_probability`；支持 `--sample-num` 读取前 N 个 sample，以及 `--resume`、`--stage probabilities`、`--sample-limit` 和 `--num-solutions` 小规模试跑；运行时通过 stderr 输出 edge 总进度、当前 edge pair 和 probability 聚合文本进度条
- `src/future_window_ik/launch/future_window_ik_generate_self_collision_dataset.launch.py`：新增 launch 入口，为自碰撞数据集生成脚本注入 Panda MoveIt/Pilz 参数；默认 `ros_log_level:=error`，压制 MoveIt INFO/WARN 刷屏但保留 stderr 进度条
- `moveit_resources/panda_moveit_config/config/panda*.srdf*`：已移除人为加入的 Panda 自身 `reason="Disabled"` 碰撞禁用项，仅保留默认 `Adjacent`/`Never`/`Default` 规则

现状：默认找解和梯形近似选解不会因自碰撞筛查被过滤；自碰撞筛查放在选解之后的 Pilz 执行验证阶段记录，写入 `ik_col`/`path_col`。

## 下一步（行动）

1. 在 ROS 2 + MoveIt 环境中运行 `colcon build --symlink-install`，并重新 `source install/setup.*`。
2. 重新运行 `planner:=trapezoid validate_with_pilz:=true window_size:=N` 的数据库选解流程，生成新的 `future_window_ik_wsN_pilz_validation.csv` 和 `result_and_collision.h5`。
3. 用新的 `ik_col`/`path_col` 统计选解后的实际执行自碰撞；不需要仅因为恢复 SRDF 碰撞矩阵而重新生成 IK 数据库。
4. 先用 `sample_num:=1 num_solutions:=20` 试跑 `future_window_ik_generate_self_collision_dataset.launch.py`，确认 Pilz/碰撞检查可用后再生成完整 `self_collision_ws3_200.h5`。

## 已完成（列表）

- 定位到自碰撞检测入口：`ctx.collision_checker`。
- 新增 `enable_self_collision_filter`，默认关闭候选/起点自碰撞过滤。
- MoveItPy collision checker 不参与默认 IK 过滤；开启结果记录时仅用于写碰撞标志。
- 将性能和可视化 launch 默认规划器改为 `pilz_industrial_motion_planner` / `PTP`。
- 已恢复 SRDF 中 Panda 自身 link pair 的碰撞检查：删除人为加入的 `reason="Disabled"` 项，保留默认相邻/永不碰撞规则。
- 新增 `data/result_and_collision.h5` 输出，`/result_and_collision` shape 为 `(num_samples, num_task_points, 1, 1, 1)`，字段为 `chosen_ik_id`、`ik_col`、`path_col`。
- 已将离线 ws3 选解流程推广为可变窗口：新增 `--window-size` / `window_size`，选解和 order 分析 CSV 列数随窗口大小变化。
- 新增路径代价排序脚本，输出每个窗口内梯形速度总时间前 10 的完整路径及 `path_rank`，并支持 `--sample-num` 限制前 N 条 sample。
- 新增自碰撞风险数据集生成脚本、ROS wrapper 和 launch 文件；输出设计文档要求的 `/edge_collision_dataset` 与 `/candidate_collision_probability`。
