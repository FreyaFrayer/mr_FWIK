# panda_test_pro 当前情况

## 目标

修改 `FutureWindowIK`：用 IK 分枝替代原全连接 DP。每个父节点到下一任务点按梯形速度时间取前 `top_num` 个候选，默认 `top_num=10`；窗口默认 `window_size=3`。

## 已完成

- IK 采样阶段不再做自碰撞检查。
- 对前 `top_num` 候选做端点自碰撞筛查，碰撞解直接剪枝，不补位。
- 对枝叶边做中间插值自碰撞检查，默认 `intermediate_collision_checks=3`。
- 在有效枝叶中按累计代价选最优路径，返回下一点 IK 解。
- `WindowCostPool` 新增分枝缓存和候选自碰撞缓存，可随滑动窗口复用。
- ROS 节点、launch、YAML、README 已接入 `top_num` 和 `intermediate_collision_checks`。
- 新增相关测试覆盖。
- performance/visualization 的执行规划已改为 Pilz `PTP`，关节配置和限位仍沿用 Panda MoveIt 配置。
- Pilz 轨迹执行过程中若检测到自碰撞，只记录并继续；CSV 增加段碰撞标记和 sample 累计碰撞段数。
- 正在修复 Pilz `INVALID_GOAL_CONSTRAINTS`：`RobotContext` 改为优先使用 MoveIt 模型关节位置 bounds，URDF hard bounds 兜底，并新增统一关节 clamp。
- TRAC-IK 已改为遵循 Panda soft limit：`joint_limits.yaml` 增加 7 轴 soft position bounds，代码侧也从 URDF `safety_controller` 解析 soft bounds 兜底。
- batch 脚本已适配自碰撞统计：新增 `self_collision_segment_summary.csv`，并补充 `top_num/candidate_count/max_attempts/...` 等显式参数。
- 修复 `ws=7 top_num=15` 卡顿：IK 分枝求解改为按每层候选合并的 DP，不再枚举指数级路径；batch 新增 `--run-timeout-s`。

## 主要文件

- `src/future_window_ik/future_window_ik/future_window_ik.py`
- `src/future_window_ik/future_window_ik/cost_pool.py`
- `src/future_window_ik/future_window_ik/types.py`
- `src/future_window_ik/future_window_ik/planning.py`
- `src/future_window_ik/future_window_ik/robot_context.py`
- `src/moveit_resources/panda_moveit_config/config/joint_limits.yaml`
- `scripts/batch_future_window_ik_performance.py`
- `src/future_window_ik/test/test_cost_pool.py`
- `src/future_window_ik/test/test_performance_csv.py`
- `src/future_window_ik/launch/*.launch.py`
- `src/future_window_ik/config/future_window_ik.yaml`
- `src/future_window_ik/package.xml`
- `README.md`

## 验证

- `compileall` 通过。
- `py_compile` 通过。
- 当前环境没有 `pytest`；用轻量 harness 手动跑了 `test_cost_pool.py` 和 `test_performance_csv.py` 的 13 个测试，全部通过。

## 下一步

在完整 ROS/MoveIt 环境中运行 `colcon build --symlink-install` 和对应 launch，验证真实 self-collision checker 下的剪枝行为与耗时。
