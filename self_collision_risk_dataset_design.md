# 自碰撞风险数据库设计方案  
## Self-Collision Risk Dataset for FutureWindowIK

## 1. 数据集目标

本数据集用于评估 FutureWindowIK 中候选 IK 解的未来自碰撞风险。

给定当前 task point 的某个候选 IK 解，向未来观察 3 个 task points，统计所有可能未来路径中发生自碰撞的比例，作为该候选解的自碰撞概率标签。

当前固定设置：

```text
window size = 3
IK solutions per task point = 200
```

对于当前候选解 \(A_i\)，未来路径形式为：

\[
A_i \rightarrow B_j \rightarrow C_k \rightarrow D_l
\]

其中：

- \(A_i\)：当前 task point 的第 \(i\) 个 IK 解；
- \(B_j\)：未来第 1 个 task point 的第 \(j\) 个 IK 解；
- \(C_k\)：未来第 2 个 task point 的第 \(k\) 个 IK 解；
- \(D_l\)：未来第 3 个 task point 的第 \(l\) 个 IK 解。

对于固定的 \(A_i\)，未来路径总数为：

\[
200 \times 200 \times 200 = 8,000,000
\]

候选解的自碰撞概率定义为：

\[
P_{\text{collision}}(A_i)
=
\frac{
\text{以 } A_i \text{ 开头的自碰撞路径数量}
}{
\text{以 } A_i \text{ 开头的所有未来路径数量}
}
\]

---

## 2. 输入数据

已有两个基础数据集：

```text
task_point_dataset_200.h5
ik_solutions_200.h5
```

其中 `ik_solutions_200.h5` 至少包含以下信息：

```text
sample_id,
task_point_id,
ik_id,
joint1,
joint2,
joint3,
joint4,
joint5,
joint6,
joint7
```

每个 sample 包含：

```text
20 个 task points
```

每个 task point 包含：

```text
200 个 IK candidate solutions
```

---

## 3. 自碰撞检测方式

每一个 edge-level 自碰撞检测使用：

```text
MoveIt + Pilz Industrial Motion Planner + PTP mode
```

对两个相邻 task point 的候选 IK 解进行 PTP 规划，例如：

```text
A_i → B_j
B_j → C_k
C_k → D_l
```

检测结果为二值标签：

```text
edge_collision_status = 1
```

表示该 PTP 轨迹中出现自碰撞。

```text
edge_collision_status = 0
```

表示该 PTP 轨迹未出现自碰撞。

本数据集不保存 `min_self_distance`，只保存是否自碰撞。

---

## 4. 最终数据集结构

最终生成文件：

```text
self_collision_ws3_200.h5
```

内部包含两张核心表：

```text
self_collision_ws3_200.h5
│
├── /edge_collision_dataset
│
└── /candidate_collision_probability
```

---

## 5. 表一：edge_collision_dataset

### 5.1 作用

`edge_collision_dataset` 用于保存相邻 task point 之间任意两个 IK 解的 PTP 自碰撞检测结果。

它是整个自碰撞风险数据库的基础。

### 5.2 表结构

```text
/edge_collision_dataset
```

字段如下：

```text
sample_id,
from_task_point_id,
to_task_point_id,
from_ik_id,
to_ik_id,
edge_collision_status
```

### 5.3 字段含义

| 字段 | 含义 |
|---|---|
| `sample_id` | 当前路径样本编号 |
| `from_task_point_id` | 起始 task point 编号 |
| `to_task_point_id` | 目标 task point 编号 |
| `from_ik_id` | 起始 task point 上的 IK 解编号 |
| `to_ik_id` | 目标 task point 上的 IK 解编号 |
| `edge_collision_status` | PTP 轨迹是否发生自碰撞，1 表示碰撞，0 表示未碰撞 |

### 5.4 示例

```text
sample_id = 0
from_task_point_id = 5
to_task_point_id = 6
from_ik_id = 1
to_ik_id = 37
edge_collision_status = 0
```

含义：

> 在 sample 0 中，从第 5 个 task point 的第 1 个 IK 解，使用 Pilz PTP 运动到第 6 个 task point 的第 37 个 IK 解，没有发生自碰撞。

---

## 6. 表二：candidate_collision_probability

### 6.1 作用

`candidate_collision_probability` 用于保存每个当前候选 IK 解的未来自碰撞概率。

这是 FutureWindowIK 在候选解排序时最直接使用的风险标签。

### 6.2 表结构

```text
/candidate_collision_probability
```

字段如下：

```text
sample_id,
task_point_id,
current_ik_id,
num_total_paths,
num_collision_paths,
collision_probability
```

### 6.3 字段含义

| 字段 | 含义 |
|---|---|
| `sample_id` | 当前路径样本编号 |
| `task_point_id` | 当前 task point 编号 |
| `current_ik_id` | 当前 task point 上的候选 IK 解编号 |
| `num_total_paths` | 从该候选解出发的未来路径总数 |
| `num_collision_paths` | 从该候选解出发的自碰撞路径数量 |
| `collision_probability` | 未来自碰撞路径占比 |

### 6.4 示例

```text
sample_id = 0
task_point_id = 5
current_ik_id = 1
num_total_paths = 8000000
num_collision_paths = 2600000
collision_probability = 0.325
```

含义：

> 对于 sample 0 中第 5 个 task point 的第 1 个 IK 解，向未来看 3 个 task points 时，共有 8,000,000 条未来路径，其中 2,600,000 条路径发生自碰撞，因此该候选解的未来自碰撞概率为 0.325。

---

## 7. 路径自碰撞标签生成逻辑

对于一条未来路径：

\[
A_i \rightarrow B_j \rightarrow C_k \rightarrow D_l
\]

它由三条 edge 组成：

```text
A_i → B_j
B_j → C_k
C_k → D_l
```

路径是否发生自碰撞由三条 edge 的检测结果决定：


\text{path\_collision}
=
\text{edge}(A_i,B_j)
\vee
\text{edge}(B_j,C_k)
\vee
\text{edge}(C_k,D_l)

也就是说，只要其中任意一条 PTP edge 出现自碰撞，则整条未来路径被认为发生自碰撞。

---

## 8. candidate_collision_probability 计算方式

对固定的当前候选解 \(A_i\)，枚举所有未来组合：

\[
B_j, C_k, D_l
\]

其中：

\[
j,k,l \in \{0,1,\dots,199\}
\]

路径总数为：

\[
N_{\text{total}} = 200^3 = 8,000,000
\]

自碰撞路径数量为：

\[
N_{\text{collision}}
=
\sum_{j=0}^{199}
\sum_{k=0}^{199}
\sum_{l=0}^{199}
\mathbb{I}
[
\text{edge}(A_i,B_j)
\vee
\text{edge}(B_j,C_k)
\vee
\text{edge}(C_k,D_l)
]
\]

最终自碰撞概率为：

\[
P_{\text{collision}}(A_i)
=
\frac{
N_{\text{collision}}
}{
N_{\text{total}}
}
\]

---

## 9. 数据生成流程

### Step 1：读取 IK 解数据

读取：

```text
ik_solutions_200.h5
```

获得每个：

```text
sample_id,
task_point_id,
ik_id
```

对应的 7 维关节角：

```text
q = [q1, q2, q3, q4, q5, q6, q7]
```

### Step 2：生成 edge_collision_dataset

对每个 sample：

```text
sample_id = 0, 1, ..., 199
```

对每一对相邻 task point：

```text
t → t+1
```

其中：

```text
t = 0, 1, ..., 18
```

对每一对 IK 解：

```text
from_ik_id = 0, 1, ..., 199
to_ik_id   = 0, 1, ..., 199
```

调用 Pilz PTP 规划：

```text
q_from → q_to
```

记录自碰撞检测结果：

```text
edge_collision_status ∈ {0, 1}
```

并写入：

```text
/edge_collision_dataset
```

### Step 3：计算 candidate_collision_probability

固定 window size = 3，因此当前 task point 的有效范围为：

```text
task_point_id = 0, 1, ..., 16
```

因为需要访问：

```text
t, t+1, t+2, t+3
```

对于每个：

```text
sample_id,
task_point_id,
current_ik_id
```

枚举：

```text
future1_ik_id = 0, 1, ..., 199
future2_ik_id = 0, 1, ..., 199
future3_ik_id = 0, 1, ..., 199
```

从 `edge_collision_dataset` 中查询三条边：

```text
edge1 = edge_collision(t,   t+1, current_ik_id, future1_ik_id)
edge2 = edge_collision(t+1, t+2, future1_ik_id, future2_ik_id)
edge3 = edge_collision(t+2, t+3, future2_ik_id, future3_ik_id)
```

若：

```text
edge1 OR edge2 OR edge3 = 1
```

则该未来路径为自碰撞路径。

统计：

```text
num_total_paths = 8000000
num_collision_paths = 所有自碰撞路径数量
collision_probability = num_collision_paths / num_total_paths
```

写入：

```text
/candidate_collision_probability
```


## 10. 最终总结

最终采用两层数据设计：

```text
self_collision_ws3_200.h5
│
├── /edge_collision_dataset
│   ├── sample_id
│   ├── from_task_point_id
│   ├── to_task_point_id
│   ├── from_ik_id
│   ├── to_ik_id
│   └── edge_collision_status
│
└── /candidate_collision_probability
    ├── sample_id
    ├── task_point_id
    ├── current_ik_id
    ├── num_total_paths
    ├── num_collision_paths
    └── collision_probability
```

该设计的核心思想是：

1. 先用 Pilz PTP 对所有相邻 IK 解组合进行 edge-level 自碰撞检测；
2. 再通过 edge-level 结果组合出未来窗口内的路径风险；
3. 最后将路径风险聚合为候选解级别的自碰撞概率；
4. 不保存完整 path-level 表，避免数据规模爆炸。

该数据库最终服务于 FutureWindowIK 的风险感知候选解选择，使算法在选择当前 IK 解时，不只考虑当前构型本身，还能考虑未来 3 个 task points 内的 PTP 自碰撞风险。
