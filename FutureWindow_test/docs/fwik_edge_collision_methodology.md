# FWIK 启用 Edge-Collision 筛选的 Methodology

## 1. 方法概述

本文档描述当前 `FutureWindow_test` 中启用 `edge_collision` 时的 Future Window Inverse Kinematics（FWIK）决策流程。该方法面向 7 自由度 Panda 机械臂，在每个控制步内对未来若干笛卡尔任务点构造滑动窗口，在线生成多组逆运动学（IK）候选解，并在关节空间中建立分层有向无环图。FWIK 首先依据受速度与加速度约束的梯形速度模型对候选路径进行时间代价排序；随后，启用的边碰撞预测模型对候选路径中的相邻关节状态边进行自碰撞筛选。最终输出当前步应执行的第一个 IK 关节目标，并通过 Pilz/PTP 规划器验证其可执行性与估计执行时间。

与仅选择窗口内最短时间路径的基础 FWIK 不同，当前流水线在排序阶段保留多个未来候选路径，并将 `edge_collision` 作为排序后的模型筛选层使用。该筛选层不向动态规划代价中加入软惩罚，而是对完整候选路径中的每条关节段进行二分类碰撞判别；若一条路径任一边被预测为碰撞，则该路径被拒绝。若所有排序路径均被预测为碰撞，系统会记录碰撞风险状态并回退到原始 FWIK 排序结果，以避免由学习模型过度保守导致决策流中断。

## 2. 输入与问题定义

给定一个任务样本，其输入包括初始关节状态

$$
q_0 \in \mathbb{R}^{7}
$$

以及按顺序排列的笛卡尔任务点序列

$$
\mathcal{T} = \{T_0, T_1, \ldots, T_{N-1}\},
$$

其中每个任务点由 MoveIt 规划坐标系下的位姿表示：

$$
T_i = [x, y, z, q_x, q_y, q_z, q_w].
$$

在第 \(t\) 个控制步，FWIK 使用长度为 \(w\) 的未来窗口：

$$
\mathcal{W}_t =
\{T_t, T_{t+1}, \ldots, T_{\min(t+w-1, N-1)}\}.
$$

当前实现默认 `window_size=3`。当序列末端剩余任务点少于窗口长度时，窗口自动截断。每个任务点在流水线中具有稳定且全局唯一的 `point_id`，用于跨重叠窗口复用 IK 候选层与边代价矩阵。

## 3. 候选 IK 生成

对于窗口中的每个任务点 \(T_l\)，算法在线调用 MoveIt/IK 生成候选关节解集合：

$$
\mathcal{Q}_l = \{q_l^1, q_l^2, \ldots, q_l^{K_l}\}, \quad q_l^i \in \mathbb{R}^{7}.
$$

候选解生成过程如下：

1. 根据关节上下限在关节空间中采样随机种子。
2. 将随机种子写入 `RobotState`，调用 MoveIt 的 `set_from_ik` 求解目标位姿。
3. 对 IK 输出执行关节限位检查。
4. 在启用唯一性筛选时，使用关节向量离散哈希去除近重复解。
5. 计算雅可比条件数相关的 `condition_ratio`，并剔除低于阈值 `condition_ratio_min` 的奇异或近奇异解。
6. 在 `enable_self_collision_filter=true` 时，可额外通过 MoveIt 自碰撞检查器剔除单个状态碰撞候选；当前 launch 默认关闭该状态级过滤，边级自碰撞由 `edge_collision` 模型承担。

随机数种子由全局 `random_seed` 与任务点 `point_id` 共同确定，因此同一任务点在相同配置下可复现地生成候选解。当前 ROS launch 默认每个任务点请求 `num_ik_solutions=50` 个候选，最大尝试次数为 `max_attempts_per_point=800`，单次 IK 超时时间为 `ik_timeout_s=0.001 s`。

## 4. 窗口图建模与边时间代价

对于窗口内的 IK 候选集，算法构造一个分层有向图。每一层对应一个未来任务点，每个节点对应该任务点的一个 IK 解。相邻层之间采用全连接边：

$$
q_l^i \rightarrow q_{l+1}^j.
$$

边权表示从一个关节状态到另一个关节状态的最短同步关节运动时间。当前实现采用每关节独立的静止到静止梯形速度模型，并取所有关节中所需时间的最大值作为该边时间代价。对于第 \(m\) 个关节：

$$
\Delta q_m = |q_{\mathrm{to},m} - q_{\mathrm{from},m}|,
$$

$$
d_{\mathrm{crit},m} = \frac{v_{\max,m}^2}{a_{\max,m}}.
$$

若 \(\Delta q_m \le d_{\mathrm{crit},m}\)，该关节为三角速度曲线：

$$
t_m = 2\sqrt{\frac{\Delta q_m}{a_{\max,m}}}.
$$

否则该关节进入梯形速度曲线：

$$
t_m = \frac{\Delta q_m}{v_{\max,m}} + \frac{v_{\max,m}}{a_{\max,m}}.
$$

最终边代价为：

$$
c(q_{\mathrm{from}}, q_{\mathrm{to}}) = \max_m t_m.
$$

该代价同时用于当前状态到窗口第一层候选的起始边，以及窗口内部相邻任务点候选之间的边。

## 5. 窗口路径排序

基础 FWIK 可通过动态规划求解窗口分层图上的最短路径：

$$
D_0(i) = c(q_{\mathrm{cur}}, q_0^i),
$$

$$
D_l(j) = \min_i \left[D_{l-1}(i) + c(q_{l-1}^i, q_l^j)\right].
$$

回溯最优末端节点即可得到总代价最小的窗口路径，并执行该路径的第一个 IK 解。

当前启用 `edge_collision` 的流水线需要保留替代路径，因此 `FWIKDecisionStream` 并非只返回单条最短路径，而是对完整窗口路径进行排序。实现采用从窗口末端向前传播的 top-\(R\) 后缀路径枚举策略，其中 \(R\) 对应参数 `future_paths_per_candidate`，默认值为 8。对于每个第一层候选 \(q_0^i\)，算法保留若干条从该候选出发的低代价未来后缀路径，再与当前状态到该候选的起始代价相加，形成候选完整路径：

$$
J(\pi) = c(q_{\mathrm{cur}}, q_0^{\pi_0}) +
\sum_{l=0}^{|\mathcal{W}_t|-2}
c(q_l^{\pi_l}, q_{l+1}^{\pi_{l+1}}).
$$

所有候选路径按 \(J(\pi)\) 升序排序，得到 `ranked_paths`。后续边碰撞筛选和 Pilz/PTP 验证均在该排序列表上进行。`chosen_path_rank` 记录最终被选中路径在原始 FWIK 排序列表中的名次；当最优路径被碰撞模型或规划器拒绝时，该值可能大于 1。

## 6. Edge-Collision 预测模型

当前 `edge_collision` 默认启用，并加载包内 checkpoint：

```text
FutureWindow_test/model_92.pt
```

模型输入是一条关节空间边的两个端点：

$$
e = [q_{\mathrm{from}}, q_{\mathrm{to}}] \in \mathbb{R}^{2 \times 7}.
$$

推理前，输入会使用 checkpoint 中保存的逐关节均值与标准差进行归一化：

$$
\hat{e}_{k,m} = \frac{e_{k,m} - \mu_m}{\sigma_m},
\quad k \in \{0,1\}, \; m \in \{1,\ldots,7\}.
$$

当前 checkpoint 的 `mode` 为 `collision_probability`。模型结构为端点序列 Transformer：两个端点首先经线性层投影到 \(d_{\mathrm{model}}=128\)，并加入端点嵌入；随后拼接一个可学习的 CLS token 和位置嵌入，经 3 层 Transformer encoder 编码，最后使用 MLP head 输出碰撞概率：

$$
p_{\mathrm{col}} = \sigma(f_\theta(e)).
$$

预测标签由阈值判定：

$$
\hat{y} =
\begin{cases}
1, & p_{\mathrm{col}} \ge \tau, \\
0, & p_{\mathrm{col}} < \tau,
\end{cases}
$$

其中 \(\hat{y}=1\) 表示该边被预测为自碰撞。若 launch 参数 `edge_collision_threshold=-1.0`，则使用 checkpoint 内保存的默认阈值；当前 checkpoint 默认 \(\tau=0.2\)。模型默认在 CPU 上执行，也可通过 `edge_collision_device` 指定设备。

checkpoint 元数据表明，模型训练数据包含 980,000 条边样本，标签中自由边 863,693 条、碰撞边 116,307 条。当前保存模型对应验证集指标约为 `val_f1=0.9228`、`val_auroc=0.9983`。这些指标用于描述当前 checkpoint 的离线分类能力，不替代在线规划器的可执行性验证。

## 7. 路径级 Edge-Collision 筛选

对排序后的每一条候选窗口路径 \(\pi\)，算法将当前关节状态与路径节点拼接为：

$$
\mathcal{P}_\pi =
[q_{\mathrm{cur}}, q_0^{\pi_0}, q_1^{\pi_1}, \ldots].
$$

随后对前 `col_win_size` 条相邻边逐一调用 `EdgeCollisionPredictor`。默认
`col_win_size=2`，且必须满足 `1 <= col_win_size <= window_size`。若碰撞窗口内任一边被预测为碰撞，则整条路径被拒绝：

$$
\mathrm{reject}(\pi)
= \exists r < \min(\mathrm{col\_win\_size}, |\mathcal{P}_\pi|-1),\;
\hat{y}(q_r, q_{r+1}) = 1.
$$

筛选过程包含两个效率优化：

1. **边预测缓存**：同一控制步内，已检查过的边会按端点关节向量四舍五入到 12 位小数后缓存，避免多个候选路径共享边时重复推理。
2. **首边分支剪枝**：若当前状态到第一层某个候选解的边被预测为碰撞，则所有共享该第一候选解的后续路径可直接拒绝，因为它们具有相同的当前执行目标边。

筛选后存在三种情况：

1. 若 `edge_collision` 未启用，所有 FWIK 排序路径直接进入执行候选集，`num_collision_rejected=0`。
2. 若至少一条路径通过边碰撞筛选，则仅保留通过筛选的路径，并将 `edge_collision_status` 记录为 0。
3. 若所有排序路径均被预测为碰撞且 `col_win_size>1`，则记录 warning，并降级到只检查首边 `q_cur -> q_0` 的 first-edge fallback；若 first-edge fallback 找到候选，则只输出该候选作为当前步目标，并将 `edge_collision_status` 记录为 1。若 `col_win_size=1` 或 first-edge fallback 仍找不到候选，则当前步状态为 `failed_edge_collision`。

`num_collision_rejected` 记录当前步中被拒绝的候选路径数量。在最终决策结果中，该字段还会累加 Pilz/PTP 规划器拒绝的不同首个 IK 目标数量，因此它反映的是进入最终选择之前被过滤或规划失败的候选数量。

## 8. Pilz/PTP 可执行性验证与执行时间估计

若配置了 `JointTargetPlanner`，正常通过 `col_win_size` 筛选的候选路径不会被立即执行，而是按排序顺序提取其第一个 IK 目标 \(q_0^{\pi_0}\)，并调用 Pilz/PTP 从当前关节状态规划到该目标。为了避免对相同首个 IK 目标重复规划，算法只尝试彼此不相近的第一步关节目标。first-edge fallback 只选择一个候选目标，不在决策阶段用 Pilz/PTP 继续搜索替代目标；后续执行流仍会对该单一目标做执行规划。

第一条返回有效 trajectory 且轨迹时长有限、非负的候选路径被选为当前步动作。若所有候选首目标均规划失败，则当前步状态为 `failed_planning`，并记录最后一次规划失败原因。若未配置规划器，则系统直接选择筛选后候选路径中的第一条路径。

执行流只使用规划返回的 trajectory duration 作为执行时间估计。流水线计时采用事件重叠模型：

$$
t_{\mathrm{step}} =
\max(t_{\mathrm{decision}}, t_{\mathrm{execution}}).
$$

当执行规划失败时，执行时间记为 -1，并将该步标记为失败。

## 9. 常用实验配置

当前 launch 默认参数如下：

| 参数 | 默认值 | 作用 |
| --- | ---: | --- |
| `method` | `fwik` | 使用 FWIK 决策流 |
| `window_size` | 3 | 当前步可见的未来任务点数量 |
| `col_win_size` | 2 | edge-collision 检查的前置相邻边数量，必须不超过 `window_size` |
| `num_ik_solutions` | 50 | 每个任务点请求的 IK 候选数量 |
| `candidate_count` | 0 | 为 0 时使用 `num_ik_solutions` |
| `future_paths_per_candidate` | 8 | 每个第一层候选保留的未来后缀路径数 |
| `max_attempts_per_point` | 800 | 单个任务点最大 IK 采样尝试次数 |
| `ik_timeout_s` | 0.001 | 单次 IK 求解超时 |
| `condition_ratio_min` | 0.0001 | 候选状态奇异性筛选阈值 |
| `enable_uniqueness_filter` | `false` | 是否剔除近重复 IK 解 |
| `enable_self_collision_filter` | `false` | 是否对单个 IK 状态做 MoveIt 自碰撞过滤 |
| `require_collision_checker` | `true` | 是否要求 MoveIt 自碰撞检查器可用 |
| `edge_collision` | `true` | 是否启用学习型边自碰撞筛选 |
| `edge_collision_model_path` | `model_92.pt` | 边碰撞模型 checkpoint |
| `edge_collision_threshold` | -1.0 | 使用 checkpoint 默认阈值 |
| `edge_collision_device` | `cpu` | 模型推理设备 |

## 10. 记录指标与状态解释

每个控制步输出以下核心字段：

| 字段 | 含义 |
| --- | --- |
| `chosen_path_rank` | 最终选择路径在原始 FWIK 排序列表中的名次 |
| `decision_time_sec` | IK 生成、路径排序、边碰撞筛选和规划验证的总决策耗时 |
| `execution_time_sec` | Pilz/PTP 轨迹时长；失败时为 -1 |
| `step_overlap_time_sec` | 重叠流水线模型下的单步时间 |
| `edge_collision_status` | 0 表示边筛选正常产生候选；1 表示发生 first-edge fallback、edge-collision 筛选失败，或最终规划阶段失败；-1 表示决策在边筛选前失败 |
| `num_collision_rejected` | 被边模型筛掉或被规划器拒绝的候选数量 |
| `step_status` | 当前步状态，如 `success`、`failed_ik_generation`、`failed_planning` |

样本级汇总进一步统计成功步数、总决策时间、总执行时间、总流水线时间、平均耗时、最大耗时以及首个失败任务点。

## 11. 算法伪代码

```text
Input:
  current joint state q_cur
  future Cartesian task window W_t
  FWIK configuration
  optional edge-collision predictor
  optional Pilz/PTP planner

1. For each task point T_l in W_t:
     Generate IK candidate layer Q_l using MoveIt/IK.
     Filter invalid candidates by joint limits, singularity threshold,
     optional uniqueness, and optional state self-collision checks.

2. Build or reuse adjacent-layer edge cost matrices:
     C_l[i, j] = trapezoid_time(q_l^i, q_{l+1}^j).

3. Rank complete window paths:
     Use backward top-R suffix enumeration.
     Add initial cost c(q_cur, q_0^i).
     Sort all candidate paths by total predicted motion time.

4. If edge_collision is enabled:
     For each ranked path:
       Form nodes [q_cur, q_0, q_1, ...].
       Predict collision for the first col_win_size adjacent edges.
       Reject the path if any checked edge is predicted colliding.
       Cache edge predictions and prune branches with colliding first edge.
     If no path remains:
       If col_win_size > 1, run first-edge fallback with edge limit 1.
       If fallback also finds no path, fail the current step.

5. Select executable first IK:
     If Pilz/PTP planner exists:
       Try distinct first IK targets in candidate order.
       Select the first target with a valid trajectory.
     Else:
       Select the first remaining candidate path.

6. Return:
     chosen first IK q_next,
     original path rank,
     decision time,
     edge-collision status,
     rejected candidate count,
     planning/execution metadata.
```

## 12. 方法学特征

该 FWIK-EdgeCollision 方法具有以下特征：

1. **前瞻性**：每一步不只考虑当前任务点，而是在短窗口内联合评估未来任务点的 IK 组合，从而降低局部最优 IK 选择导致的后续运动代价。
2. **时间一致性**：边权直接建模受速度和加速度限制的同步关节运动时间，使路径排序与执行时间估计具有明确物理含义。
3. **在线生成**：IK 候选在运行时由 MoveIt/IK 生成，不依赖预先存储的 IK 解数据库。
4. **边级碰撞感知**：学习模型判断的是两个关节状态之间的运动边，而非单点状态，从而更接近实际从当前状态移动到目标状态时的风险。
5. **保守但不中断**：碰撞预测作为筛选层优先排除高风险路径；当所有路径被模型判为碰撞时，系统采用显式回退策略，保持实验流水线连续性并通过状态字段暴露该风险。
6. **常驻缓存**：候选层和边代价矩阵随滑动窗口复用，可减少重叠窗口中的重复 IK 生成与时间代价计算。
