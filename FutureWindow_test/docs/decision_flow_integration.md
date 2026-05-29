# 新决策流算法接入说明

本文档说明 `FutureWindow_test` 当前三段式流水线的接口契约，重点面向新增“决策流算法”的接入。代码入口主要在：

- `future_window_pipeline/pipeline_node.py`
- `future_window_pipeline/streams.py`
- `future_window_pipeline/mcc_decision_stream.py`
- `future_window_pipeline/relaxedik_decision_stream.py`
- `future_window_ik/types.py`

当前流水线由三段组成：

```text
TaskStream -> DecisionStream -> ExecutionStream -> CSV/Summary/VisualTrace
```

其中 `TaskStream` 负责按样本读取任务点，`DecisionStream` 负责从当前关节状态和任务点中选择下一步关节目标，`ExecutionStream` 负责用 Pilz/PTP 规划并返回轨迹执行时间。

## 1. 总体调用链

ROS launch 启动 `future_window_pipeline.pipeline_node:main()` 后，主流程如下：

1. 读取 ROS 参数，构造 `FutureWindowIKConfig`。
2. 调用 `load_robot_context(...)` 初始化 MoveIt/RobotContext。
3. 构造 `TaskStream`，读取 `task_point_dataset.npz`。
4. 构造 `JointTargetPlanner`，作为执行流和部分决策流的 Pilz/PTP 规划器。
5. 根据 `method` 构造具体决策流：
   - `fwik` -> `FWIKDecisionStream`
   - `mcc` -> `MCCDecisionStream`
   - `relaxedik` -> `RelaxedIKDecisionStream`
6. 构造 `ExecutionStream`。
7. 调用 `_run_pipeline(...)` 逐样本、逐任务点执行流水线。
8. 输出 `steps.csv`、`summary.csv`，并按需输出 visual trace。

新增算法通常需要新增一个 `DecisionStream` 类，然后在 `pipeline_node.py` 里注册新的 `method` 分支。

## 2. 任务流接口

### 2.1 数据集格式

`TaskStream` 读取 `task_point_dataset.npz`，当前要求至少包含：

```text
task_poses[sample, point, 7]
initial_joint_positions[sample, 7]
```

其中 `task_poses[..., 7]` 的位姿格式为：

```text
[x, y, z, qx, qy, qz, qw]
```

### 2.2 TaskSample

`TaskStream.iter_samples()` 逐个返回 `TaskSample`：

```python
@dataclass(frozen=True)
class TaskSample:
    sample_id: int
    sample_index: int
    initial_q: np.ndarray
    task_points: tuple[TaskPoint, ...]
```

字段含义：

| 字段 | 含义 |
| --- | --- |
| `sample_id` | 输出 CSV 中使用的样本编号，默认从 `sample_id_base=1` 开始 |
| `sample_index` | 数据集内的 0-based 样本下标 |
| `initial_q` | 当前样本起始关节角，形状应为 `(dof,)`，Panda 默认为 7 |
| `task_points` | 当前样本的任务点序列 |

### 2.3 TaskPoint

任务点类型定义在 `future_window_ik/types.py`：

```python
@dataclass(frozen=True)
class TaskPoint:
    point_id: int
    pose_xyzw: Sequence[float]
    name: str = ""
    sample_index: int | None = None
    task_point_index: int | None = None
```

接入新算法时重点使用：

| 字段 | 含义 |
| --- | --- |
| `point_id` | 跨滑动窗口稳定且全局唯一的任务点 ID，可用于缓存 |
| `pose_xyzw` | MoveIt 规划坐标系下的目标位姿 `[x,y,z,qx,qy,qz,qw]` |
| `task_point_index` | 样本内任务点下标，通常等于 `_run_pipeline` 中的 `task_point_id` |

### 2.4 窗口接口

若算法需要未来窗口，使用：

```python
window_points = task_stream.get_window(
    sample=sample,
    step_id=task_point_id,
    window_size=window_size,
)
```

该接口会返回从当前任务点开始、最多 `window_size` 个 `TaskPoint`。样本末尾剩余任务点不足时自动截断。

若算法只需要当前任务点，直接使用：

```python
task_point = sample.task_points[task_point_id]
```

## 3. 决策流接口契约

### 3.1 现有调用签名

`_run_pipeline(...)` 根据 `method` 调用不同签名：

```python
# FWIK: 窗口型算法
decision = decision_stream.decide(
    current_q=current_q,
    window_points=window_points,
    sample_id=sample.sample_id,
    task_point_id=task_point_id,
)

# MCC / RelaxedIK: 单点型算法
decision = decision_stream.decide(
    current_q=current_q,
    task_point=task_point,
    sample_id=sample.sample_id,
    task_point_id=task_point_id,
)
```

新增算法需要先确定自己是“窗口型”还是“单点型”，再在 `_run_pipeline` 中增加对应分支。

### 3.2 返回类型 DecisionResult

所有决策流必须返回 `DecisionResult`：

```python
@dataclass(frozen=True)
class DecisionResult:
    chosen_q: np.ndarray | None
    chosen_path_rank: int
    decision_time_sec: float
    edge_collision_status: int
    num_collision_rejected: int
    step_status: str
    planning_result: Any | None = None
    trajectory_duration_sec: float = -1.0
    failure_reason: str = ""
```

字段约定：

| 字段 | 成功时 | 失败时 |
| --- | --- | --- |
| `chosen_q` | 下一步目标关节角，形状 `(dof,)` | `None` |
| `chosen_path_rank` | 被选候选的排名；流水线只记录不解释 | `-1` |
| `decision_time_sec` | 决策耗时，建议用 `perf_counter()` 计时 | 失败前已消耗的决策耗时 |
| `edge_collision_status` | 无碰撞风险或未使用碰撞筛选时通常为 `0` | IK/未知错误通常为 `-1`；规划或碰撞相关失败可用 `1` |
| `num_collision_rejected` | 被碰撞筛选或规划拒绝的候选数量 | 已知拒绝数量，没有则为 `0` |
| `step_status` | `"success"` | 建议使用 `"failed_ik_generation"`、`"failed_planning"`、`"failed_unknown"` 或自定义清晰状态 |
| `planning_result` | 如果决策流内部已经规划，可传入兼容 `JointPlanResult` 的结果以避免执行流重复规划 | 通常为 `None`，若有最后一次失败规划结果也可传入 |
| `trajectory_duration_sec` | 决策流内部规划得到的轨迹时长，可记录；当前 `_run_pipeline` 不直接用它计算 CSV | `-1.0` |
| `failure_reason` | 空字符串 | 人类可读的失败原因，会进入 summary |

注意：`chosen_path_rank` 的基准不是统一强制的。现有 FWIK 使用 1-based 排名，MCC/RelaxedIK 使用 0-based 排名。新增算法应在自己的文档或命名中说明该字段语义；流水线只把它写入 CSV。

### 3.3 成功返回要求

成功时必须满足：

1. `chosen_q` 不是 `None`。
2. `chosen_q` 可转换为有限浮点 `np.ndarray`。
3. `chosen_q` 维度与机器人 DOF 一致，Panda 默认为 7。
4. `step_status == "success"`。
5. 如果传入 `planning_result`，它应至少兼容 `ExecutionStream` 对 plan 的访问：
   - `status`
   - `trajectory_time_s`
   - `planning_elapsed_s`
   - `note`
   - 可选 `trajectory_msg`

若决策流没有做执行规划，设置 `planning_result=None`，后续 `ExecutionStream` 会调用 Pilz/PTP 规划。

### 3.4 失败返回要求

失败时建议不要把异常抛出到 `_run_pipeline`，而是在 `decide()` 内捕获并返回失败 `DecisionResult`。这样 CSV 和 summary 可以保留失败位置和原因。

典型失败返回：

```python
return DecisionResult(
    chosen_q=None,
    chosen_path_rank=-1,
    decision_time_sec=float(perf_counter() - start_time),
    edge_collision_status=-1,
    num_collision_rejected=0,
    step_status="failed_unknown",
    planning_result=None,
    trajectory_duration_sec=-1.0,
    failure_reason=str(exc),
)
```

### 3.5 最小决策流模板

单点型算法模板：

```python
from __future__ import annotations

from time import perf_counter
from typing import Any, Sequence

import numpy as np

from future_window_ik.types import FutureWindowIKConfig, TaskPoint
from .streams import DecisionResult


class MyDecisionStream:
    def __init__(
        self,
        config: FutureWindowIKConfig,
        robot_context: Any,
        *,
        pilz_planner: Any | None = None,
        logger: Any | None = None,
    ) -> None:
        self.config = config
        self.robot_context = robot_context
        self.pilz_planner = pilz_planner
        self.logger = logger

    def decide(
        self,
        *,
        current_q: Sequence[float],
        task_point: TaskPoint,
        sample_id: int,
        task_point_id: int,
    ) -> DecisionResult:
        del sample_id, task_point_id
        start_time = perf_counter()
        try:
            current = np.asarray(current_q, dtype=float).reshape(-1)
            if not np.all(np.isfinite(current)):
                raise ValueError("current_q contains non-finite values")

            # TODO: 在这里调用你的算法，输出下一步目标关节角。
            chosen_q = self._solve_next_joint_target(current, task_point)
            chosen_q = np.asarray(chosen_q, dtype=float).reshape(-1)

            return DecisionResult(
                chosen_q=chosen_q,
                chosen_path_rank=0,
                decision_time_sec=float(perf_counter() - start_time),
                edge_collision_status=0,
                num_collision_rejected=0,
                step_status="success",
                planning_result=None,
                trajectory_duration_sec=-1.0,
            )
        except Exception as exc:
            return DecisionResult(
                chosen_q=None,
                chosen_path_rank=-1,
                decision_time_sec=float(perf_counter() - start_time),
                edge_collision_status=-1,
                num_collision_rejected=0,
                step_status="failed_unknown",
                planning_result=None,
                trajectory_duration_sec=-1.0,
                failure_reason=str(exc),
            )
```

窗口型算法只需把 `task_point` 参数替换为 `window_points`：

```python
def decide(
    self,
    *,
    current_q: Sequence[float],
    window_points: Sequence[TaskPoint],
    sample_id: int,
    task_point_id: int,
) -> DecisionResult:
    ...
```

## 4. 执行流接口

`ExecutionStream` 负责把决策流输出的 `chosen_q` 转换成执行时间。

```python
execution = execution_stream.execute(
    start_q=current_q,
    goal_q=decision.chosen_q,
    planning_result=decision.planning_result,
)
```

`ExecutionStream.execute(...)` 的行为：

1. 若 `planning_result` 不为 `None`，直接使用它。
2. 若 `planning_result is None`，调用 `pilz_planner.plan(start_q, goal_q)`。
3. 若 plan 的 `status != "ok"`，返回 `execution_status="failed_planning"`。
4. 若 plan 的 `trajectory_time_s` 非有限或小于 0，也视为规划失败。
5. 成功时返回轨迹时长作为 `execution_time_sec`。

返回类型：

```python
@dataclass(frozen=True)
class ExecutionResult:
    trajectory_duration_sec: float
    execution_status: str
    planning_elapsed_sec: float
    final_joint_positions: np.ndarray
    note: str = ""
    trajectory_msg: Any | None = None
```

如果你的新决策流内部已经对多个候选做了 Pilz/PTP 验证，建议把选中候选的 plan 放入 `DecisionResult.planning_result`，这样执行流不会重复规划。

## 5. _run_pipeline 中的状态推进规则

当前 `_run_pipeline(...)` 的关键规则如下：

1. 每个样本从 `sample.initial_q` 开始。
2. 每一步把当前关节状态 `current_q` 传给决策流。
3. 决策失败，即 `decision.chosen_q is None`：
   - 写一行失败 step。
   - `method == "mcc"` 时继续下一个任务点。
   - 其他现有方法会结束当前样本的后续步骤。
4. 决策成功后进入执行流。
5. 执行成功时，`current_q = decision.chosen_q`。
6. 执行失败时，也会记录失败 step，并将 `current_q = decision.chosen_q` 后继续后续任务点。

如果新算法希望“决策失败后继续”或“执行失败后中断样本”，需要在 `_run_pipeline` 中为新 `method` 明确增加策略。

## 6. 计时和 CSV 字段

单步 CSV 字段固定为：

```text
sample_id, task_point_id, chosen_path_rank, decision_time_sec,
execution_time_sec, step_overlap_time_sec, edge_collision_status,
num_collision_rejected, step_status
```

`step_overlap_time_sec` 由 `PipelineTimer.step_overlap_time_sec(...)` 计算：

```python
step_overlap_time_sec = max(decision_time_sec, execution_time_sec)
```

若执行失败或未执行，`execution_time_sec = -1.0`，此时：

```python
step_overlap_time_sec = decision_time_sec
```

样本 summary 中会累计：

- `total_decision_time_sec`
- `total_execution_time_sec`
- `total_pipeline_time_sec`
- `avg_decision_time_sec`
- `avg_execution_time_sec`
- `max_decision_time_sec`
- `max_execution_time_sec`
- `failed_task_point_id`
- `failure_reason`

新增算法通常不需要改 CSV 列。只有当你确实需要新列时，才同时修改 `STEP_COLUMNS`、`SUMMARY_COLUMNS`、写 CSV 函数和相关测试。

## 7. 新算法注册步骤

假设新增方法名为 `myalgo`，推荐步骤如下。

### 7.1 新增决策流文件

新增：

```text
future_window_pipeline/myalgo_decision_stream.py
```

在其中实现 `MyAlgoDecisionStream.decide(...) -> DecisionResult`。

### 7.2 修改 method 校验

在 `pipeline_node.py` 的 `_normalize_method(...)` 中加入新方法：

```python
if method not in {"fwik", "mcc", "relaxedik", "myalgo"}:
    ...
```

如果新方法有模式别名，也需要仿照 `_resolve_method_and_mcc_mode(...)` 增加解析逻辑；否则保持简单 method 字符串即可。

### 7.3 修改主流程实例化

在 `pipeline_node.py` 顶部导入新类：

```python
from .myalgo_decision_stream import MyAlgoDecisionStream
```

在 `main()` 的决策流构造分支中加入：

```python
elif method == "myalgo":
    decision_stream = MyAlgoDecisionStream(
        config=config,
        robot_context=ctx,
        pilz_planner=pilz_planner,
        logger=node.get_logger(),
    )
```

### 7.4 修改 _run_pipeline 调用分支

如果是单点型算法：

```python
elif method == "myalgo":
    decision = decision_stream.decide(
        current_q=current_q,
        task_point=task_point,
        sample_id=sample.sample_id,
        task_point_id=task_point_id,
    )
```

如果是窗口型算法：

```python
elif method == "myalgo":
    window_points = task_stream.get_window(
        sample=sample,
        step_id=task_point_id,
        window_size=window_size,
    )
    decision = decision_stream.decide(
        current_q=current_q,
        window_points=window_points,
        sample_id=sample.sample_id,
        task_point_id=task_point_id,
    )
```

### 7.5 增加 launch 参数

在 `launch/future_window_pipeline.launch.py` 中：

1. 增加 `DeclareLaunchArgument("myalgo_xxx", default_value="...")`。
2. 在 `_launch_setup(...)` 的 `node_params` 中加入公共参数，或仿照 FWIK 的条件分支只在 `method == "myalgo"` 时加入。

当前 FWIK 的 edge-collision 参数只在 `method == "fwik"` 时传入。新增算法若有专属参数，也建议使用 method 条件分支，避免其他算法收到无关参数。

### 7.6 补测试

建议至少补以下测试：

1. `pipeline_node._normalize_method` 或 method 解析能接受新方法。
2. `_run_pipeline(...)` 能用 fake decision stream 跑通新方法调用签名。
3. 决策成功时能写出正确 `StepRecord` 和 `SampleSummary`。
4. 决策失败时的样本中断或继续策略符合预期。
5. 如果新增 launch 参数，测试 launch 文件包含这些参数并传入 node params。

已有测试集中大量使用 fake stream，可以参考：

- `test_run_pipeline_records_mcc_failed_steps_and_continues_sample`
- `test_run_pipeline_records_relaxedik_planning_failure_contract`
- `test_run_pipeline_fwik_planning_failure_falls_back_to_chosen_q`

## 8. 常见接入模式

### 8.1 算法只输出一个关节目标

适合 RelaxedIK 一类算法：

1. 输入 `current_q + task_point`。
2. 输出一个 `chosen_q`。
3. `planning_result=None`。
4. 由 `ExecutionStream` 统一做 Pilz/PTP 规划。

优点是接入最简单；缺点是如果该目标规划失败，算法没有机会在决策阶段切换到备选候选。

### 8.2 算法输出多个候选并内部规划筛选

适合 MCC/FWIK 一类算法：

1. 输入 `current_q + task_point/window_points`。
2. 生成候选 `q`。
3. 按算法自己的代价排序。
4. 对候选依次调用 `pilz_planner.plan(current_q, candidate_q)`。
5. 选第一条 `status == "ok"` 且 `trajectory_time_s` 有效的候选。
6. 返回 `DecisionResult(..., planning_result=plan)`。

这样可以避免执行流重复规划，并且可以把规划拒绝计入 `num_collision_rejected`。

### 8.3 算法需要未来窗口缓存

若新算法需要跨滑动窗口缓存，推荐使用 `TaskPoint.point_id` 作为缓存 key。`TaskStream` 已经保证同一样本内每个任务点 ID 稳定，并通过 sample stride 避免不同样本之间意外复用相同点身份。

样本级缓存需要在 `sample_id` 变化时清空，FWIK 的 edge-collision cache 就采用这种模式。

## 9. 接入前检查清单

- 新决策流 `decide()` 总是返回 `DecisionResult`，不让普通算法异常直接冒泡。
- 成功时 `chosen_q` 是有限的 1D 浮点数组，长度等于机器人 DOF。
- 失败时 `chosen_q=None`、`chosen_path_rank=-1`、`failure_reason` 非空。
- 如果内部调用了 Pilz/PTP，成功 plan 通过 `planning_result` 传给执行流。
- 如果方法需要未来窗口，`_run_pipeline` 中使用 `task_stream.get_window(...)`。
- 如果方法只需要当前点，`_run_pipeline` 中传入 `task_point`。
- 新 method 已加入 `_normalize_method(...)`、`main()` 构造分支、`_run_pipeline(...)` 调用分支。
- 新 launch 参数已声明并传给 node。
- 测试覆盖成功、失败、规划失败和参数解析。
