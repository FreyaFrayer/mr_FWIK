# panda_test 自碰撞检测修改状态

## 我在做什么（目标）

将当前 MoveItPy PlanningScene 自碰撞检测替换或包装为自定义检测器，尽量不改 `FutureWindowIK` 主流程。

接口保持：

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

- `future_window_ik/robot_context.py`：构建 `ctx.collision_checker`
- `future_window_ik/future_window_ik.py`：候选过滤与插值边惩罚
- `future_window_ik/performance_node.py`：起始构型校验

现状：单个 IK 候选碰撞会被直接过滤；插值路径碰撞只在 `enable_self_collision_penalty=True` 时检查，并通过 `w_col` 增加边代价。

## 下一步（行动）

1. 明确自定义检测器输入：只用 `q`，还是需要 `RobotState` / link 位姿 / 几何信息。
2. 在 `robot_context.py` 增加自定义 checker builder。
3. 决定切换方式：直接替换，或加参数在 MoveIt / custom 间切换。
4. 补测试：候选过滤、`None` 处理、插值路径碰撞惩罚。

## 已完成（列表）

- 定位到自碰撞检测入口：`ctx.collision_checker`。
- 确认接口：`RobotState -> Optional[bool]`。
- 确认替换点：`robot_context.py` 中 checker 的构建逻辑。
- 确认行为：候选硬过滤，路径碰撞可选惩罚。
