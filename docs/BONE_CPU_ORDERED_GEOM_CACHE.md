# Bone CPU 有序几何缓存

Windows 原生 CPU 默认选择本地历史实测的 `mix_best`：点面对缓存不等全批完成；点边对缓存等全批完成；边边对使用有序接管，允许符合条件的已连接树。其他平台不自动启用该 Windows 选择。这仅切换 CPU 查询与回放，不切换材料、网格摩擦、缩步或 CUDA 路径。

## 运行时开关

环境变量在**新启动的求解器进程**中生效，修改不需要重新编译。现有 Blender 插件无需修改，也没有新增面板。

| 环境变量 | 取值 |
| --- | --- |
| `PPF_BONE_CPU_ORDERED_GEOM_CACHE` | `0` 一次关闭三类；`1` 选择启用方案，仍可逐类覆盖 |
| `PPF_BONE_CPU_ORDERED_GEOM_PF` | `original`、`empty-only`、`cache`、`barrier` |
| `PPF_BONE_CPU_ORDERED_GEOM_PE` | `original`、`empty-only`、`cache`、`barrier` |
| `PPF_BONE_CPU_ORDERED_GEOM_EE` | `original`、`nowait`、`pairs`、`fused`、`takeover` |
| `PPF_BONE_CPU_ORDERED_GEOM_EE_LINKED` | `0` 或 `1`；仅用于 `pairs`、`fused`、`takeover`，链接布局仍需通过原安全条件 |
| `PPF_BONE_CPU_ORDERED_GEOM_TRACE` | `1` 输出所选方案 |
| `PPF_CPU_ORDERED_PROBE_TRACE` / `PPF_CPU_ORDERED_PROBE_TAKEOVER_TRACE` | `1` 分别输出实际探测回放及接管诊断；计时时关闭 |

`empty-only` 只跳过已证实无接触的查询。`cache` 并行暂存有效几何，主线程按原顺序处理；`barrier` 收齐点查询再按原序处理。缓存缺失、迟到、容量或布局不合条件时回原路径。缓存不拥有摩擦历史、计数或矩阵写入；所有生产写入仍经同一有序入口，试步和接受后的摩擦历史提交没有变化。

旧脚本可继续使用原有 `PPF_CPU_*` 模式。历史五开关为 `POINT_PAIR_CACHE=both`、`POINT_PAIR_CACHE_BARRIER=pe`、`ORDERED_PROBE_TAKEOVER=1`、`SHELL_EE_FUSED_PAIRS=1`、`EE_LINKED_PAIR_CACHE=1`（均加 `PPF_CPU_` 前缀）。显式旧模式保留旧的组合语义；新的逐类变量优先，新的全局关闭优先于全部模式。
