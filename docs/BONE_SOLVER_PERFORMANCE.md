# 骨骼求解与后端优化

Windows CPU 与 CUDA 使用同一个源码根。构建入口和依赖见 [构建说明](../BUILDING_BONES.md)。Windows 启动器按实际后端启用下表的优化。完整启动设置见[启动配置](../frontend/_bone_trial_options.py)。

## 原生求解

下表的 `driver/` 相对于 `crates/ppf-cts-solver/src/`。各项优化根据当步的矩阵、约束和接触数据决定是否适用。

| 后端 | 已启用的方法 | 实现入口 |
| --- | --- | --- |
| CPU、CUDA | 对合格的纯刚体 FP32 系统，用每体六自由度的完整算子和紧凑块 Cholesky 求解。候选解和精化使用当轮原生算子重算真实残差。新会话使用全向量相对 L1，旧存档沿用先前的分组判定。预算、分解或残差检查失败时继续原生求解。混合 FEM 保留自由网格行。 | `driver/pcg.rs`、`driver/full_body_native.rs`、`driver/compact_full_body_factor.rs` |
| CPU、CUDA | 捕获当前矩阵时复用顶点体索引和旋转坐标，按原有次序累加至连续 6×6 块。关节 Hessian 仅导出实际宽度内的项。 | `driver/body_block_projection.rs`、`driver/body_block_compact.rs`、`driver/compact_joint_export.rs` |
| CUDA | 纯刚体直解按实际接触准入。没有装配接触时，符合约束条件且每个球铰连通分量均有运动根锚定的自由飞行也可尝试。 | `driver/pcg.rs`、`driver/anchored_flight.rs` |
| CUDA | 对符合条件的设备常驻 PCG 和经典 PCG 乘积使用 CUDA Graph 重放，逐轮执行停止和错误检查。运动根达到原结束条件且接受时钟精确保留根事件端点时直接进入最终修正。 | `driver/pcg.rs`、`driver/step.rs` |
| CPU | 用查询盒和刚体叶盒剔除无贡献查询。纯刚体的边边、点面和点边查询可先并行探测。骨布混合时对自由壳使用保守包围盒，保留双向接触。最终相交先并行探测，有候选时仍走原有序记录路径。 | `driver/rigid_query_cull.rs`、`driver/contact.rs`、`driver/intersection.rs` |
| CPU | 邻接证明所有边都由合法邻面覆盖时省去独立点边 CCD。存在裸边、邻接不全时执行原查询。第二次网格扫掠在完整证明与接受端点一致时复用。CPU 启动值为 `PPF_B31_CERTIFICATE_MODE=off`、`PPF_B32_CERTIFICATE_MODE=reuse`。CUDA 沿用其两处已有的证明复用。 | `driver/covered_point_edge.rs`、`driver/collider.rs`、`driver/step.rs` |
| CUDA | 动态面、边和点碰撞树的兼容同层 refit 合并提交。点面 CCD 在严格内点胜出时复用已算分离向量，正规浮点数走等价的最低位运算，特殊值沿用原算法。该算术仅在三个 CUDA 点面扫掠调用处实例化。 | `driver/contact.rs`、`kernels/contact/aabb_refit_siblings.kernel.cpp`、`kernels/contact/ccd_sweep.kernel.cpp`、同目录的 `accd.hpp` 与 `distance.hpp` |
| CPU、CUDA | 对静止或单段仿射平移的硬 Pin，按 CCD 接受的前缀重采样约束，核对姿态、时长与场景时钟。超出适用域使用原有缩步和回滚。 | `backend.rs`、`driver/step.rs`、`driver/affine_pin_prefix_test.rs` |

## 根骨骼运动与允许穿透

自动允许穿透的纯刚体根运动，在原整段曲线 CCD 无法认证时，可用同一物理中点对现有候选做两段复核。活动根按原作者曲线采样，自由顶点按相同时间比例插值。两段分别计算保守包络及中点舍入误差，各自执行原生 CCD 与解析碰撞检查。仅两段均通过时保留原候选，提交前的其他校验、终点和物理时钟不变。检查失败时恢复整段检查的碰撞见证，沿用原缩步和局部放行路径。保护关系和碰撞掩码继续生效。

此优化要求优先完成、自动刚体范围、活动旋转根、全部顶点属于刚体，没有普通布料、Rod、Tet、Stitch、颗粒、额外物体动画或用户碰撞时间窗口。内部生成的过滤掩码继续使用。整段检查通过时不计算中点，也不追加分段 CCD。独立试验须设置 `PPF_ESCAPE_RIGID_CURVE_REFINE=1` 才启用两段复核，`PPF_ESCAPE_RIGID_CURVE_TRACE=1` 输出 `PPF_ROOT_CURVE_REFINE` 的分段结果和耗时。

纯刚体自动模式还可在同一 Newton 试算中提前识别单对持续阻挡。新路径要求原生网格扫掠连续三次发现同一获准对象对，一端受驱动，另一端可动。首次从偶数轮开始，下一轮仅在已有紧迫证据时增加一次采样。碰撞比例均小于 `0.0005`，累计推进小于 `0.25`，三次推进增量小于 `0.002`，碰撞比例不得相对上一轮上升超过 5%。候选不唯一、邻近原生槽无法解码或与主记录不符、对象对变化、采样中断、进度回退或保护规则不允许时，清除该证据并沿用原检测。确认后仍先回滚到已接受状态，再局部放行并重算。更早放行可能改变动画轨迹，且不保证所有阻塞都能解除。

新放行检测依赖既有 `PPF_ESCAPE_RIGID_EARLY_PRESSURE=1` 与 `PPF_ESCAPE_RIGID_BATCH=1`，并限无额外重采样的活动根刚体自动路径。独立试验须设置 `PPF_ESCAPE_RIGID_EARLY_LOCAL=1` 才启用新增检测，`PPF_ESCAPE_RIGID_EARLY_TRACE=1` 输出奇数轮采样和触发记录。

独立 Q 试用还可设置 `PPF_ESCAPE_RIGID_CURVE_QUARTERS=1`，对两段复核中仍未通过、且取得允许碰撞范围内活动根原生见证的半段再细分。它依赖 `PPF_ESCAPE_RIGID_CURVE_REFINE=1`，对于无可靠根见证、自由体之间的碰撞和受保护对象保留原拒绝。自由点按完整区间的原始端点与绝对时刻插值，子段计入两端舍入误差。子段均通过时才保留原候选，失败或错误仍恢复整段见证。`PPF_ESCAPE_RIGID_CURVE_TRACE=1` 也会输出 `PPF_ROOT_CURVE_QUARTERS` 的见证类别、追加查询次数和救回情况。

以上三个试验变量仅在值精确为 `1` 时启用。未设置、`0` 和其他值均关闭。普通源码构建沿用原来的缩步、放行和保护规则。变量在进程首次读取时确定，A/B 对照需分别启动进程，不需要在 Blender 面板新增设置。

CPU 定向测试已通过，包括两根相向运动的包络、自由点中点精度、见证恢复、真实 CCD 的前半和后半弧中碰撞、整段保守拒绝而两段通过，以及局部早放行的连续证据和原生近邻槽歧义拒绝。以下命令从仓库根目录执行，构建环境按[构建说明](../BUILDING_BONES.md)配置。

```powershell
cargo test -p ppf-cts-solver --features cpu root_curve_refine_
cargo test -p ppf-cts-solver --features cpu root_curve_quarters_
cargo test -p ppf-cts-solver --features cpu local_early_requires_independent_tight_nonrecovering_unique_hits
cargo test -p ppf-cts-solver --features cpu local_early_switch_requires_exact_one
cargo test -p ppf-cts-solver --features cpu rigid_local_uniqueness_rejects_ambiguous_near_slots
```

以上测试覆盖指定的算法和 CPU 路径，不代表其他后端或整场动画的性能。180 帧场景的整程耗时和正常场景开销以各自独立实测记录为准。

### 原生终点与 PMX 直接解试验

直接启动求解器时，`PPF_RIGID_ENDPOINT_CERTIFY` 与 `PPF_RIGID_PMX_DIRECT_FAST` 仅在值为 `1` 时启用。2027.01.01+ 的 CPU 和 CUDA 前端会清除终点预审开关，并为满足条件的场景启用 PMX 直接解优化。终点预审面向符合条件的纯刚体原生根运动。端点已就绪时可进入最终轮，端点尚未就绪时可对剩余运动执行完整 CCD 预审。EP3 将原有 `root_boundary_sliver_would_form` 小于 100 ns 的判断作为额外必要条件；通过预审后仍执行原最终轮和时间验收。预审不构成最终轮的碰撞证书；不符合条件或检查未通过时沿用原生推进和回退路径。此试验不适用于混合场景的通用推进。

后者面向合格的纯刚体 PMX 关节系统：同一 Newton 轮拟合和冻结成功后复用该轮刚体拟合，并按需延迟预条件器构建。直接解被拒绝或不适用时，原生求解路径按需完整构建预条件器；直接解仍以当轮原生算子检查真实残差。该试验不调低 `cg_tol`。不同求解迭代路径可能改变自由体的位姿，不能承诺轨迹逐位一致。原生根允许参与；外部物体运动、硬约束、自由点和混合系统不属于此优化域。

设置 `PPF_RIGID_ENDPOINT_TRACE=1` 可输出终点预审信息；设置 `PPF_RIGID_PMX_DIRECT_FAST_TRACE=1` 可输出准入、拟合复用、懒构建和实际预条件器回退信息。各试验应在单独进程中启用，源码试验不代表正式发布。

EP3 CPU 定向测试结果为 141 项通过、0 项失败、2 项夹具跳过。上一版相同逻辑的 protected-palm 场景中，将直接解预算设为 1 字节时，CPU 和 CUDA 分别有 519 次、491 次预算拒绝并正常回退。EP3 CPU 在第 20 帧以 192 轮真实提交，但后续自由体轨迹偏差达到 137.03 mm，且多发生 3 次放行，因此目前仅作为开发试验，不升为默认。这些证据不证明其他场景的性能和轨迹。测试与构建环境参见[构建说明](../BUILDING_BONES.md)。

## CUDA 默认优化

CUDA 默认复用刚体直接解的临时缓冲和组装材质块、关节块的存储空间。每轮仍读取当前数据、重建矩阵，并使用当轮算子验收直接解的真实残差。碰撞偏移为精确正零且相应条件成立时，跳过必定无结果的点–点或边–边相交查询。CCD、接触装配及面–边相交检查继续执行。CPU 默认关闭这三项。适用条件见[普通网格求解与续算](EXPERIMENTAL_MESH_SOLVER.md)。

## 插件及旧会话

### MMD 关节限位

新建 MMD 会话时，前端查询所选原生程序的 `--pmx-joints-capability-json`。支持 `limit_penalty_policy_v1` 且世界缩放为 1、名义时间步在 `[1e-6, 1]` 秒内时，前端将版本、`omega_dt` 和名义时间步保存到 `bin/pmx_joints_v1.json`。面板的 CG 容差仍控制线性求解的收敛。模型自带的位置和角度限位、各轴锁定方式及显式弹簧继续传给后端。

原生端以两端刚体的静止顶点分布及质量计算限位罚刚度。一对刚体的平移权重取旧上限 `200000 N/m` 与 `m_eff * (omega_dt / dt)^2` 中较小者，其中 `m_eff = m_a * m_b / (m_a + m_b)`。转动权重的算法相同，上限为 `2000 N·m/rad`，质量项换为两端最大主惯量的折合值。每个关节共用一个平移、一个转动权重。该近似将运动根也视作可移动端，并忽略锚点偏心耦合。降低罚刚度会改变限位柔顺性和动画轨迹，尤其影响轻小的刚体；实际权重范围记入 `output/pmx_joint_native_receipt.json`。

无此字段的旧 PMX 会话沿用原固定刚度。续算会校验原始构建记录与输入，并使用已保存的策略。通过远端更新名义时间步并从头运行时，使用新步长计算限位刚度；若保留了上一轮的非零检查点，服务必须先标记这些检查点属于旧参数。普通父骨关节和纯网格没有 PMX 策略。实现入口为 `frontend/_pmx_joints_.py` 和 `crates/ppf-cts-solver/src/pmx_joints.rs`。

### 传输、构建与取回

普通 Transfer 成功编码骨骼动作后，同一 Blender 会话内的后续传输可复用动作采样。骨骼动画、依赖或帧范围变化时重新采样。一次 Build 内复用已验证的产品身份和已查到的 PMX、跨链能力，最后再次查询使用过的能力。新 Build 会重新验证。取回一帧有多个网格时，插件按需查询场景内缓存键的重名次数，以保留原有的目标匹配规则。

“更新远程参数”上传参数包，服务复用已传几何重新构建。更改已有骨骼关节的数值后点“运行”开始新模拟；单纯延长同一模拟的帧数可以沿用原检查点，但动画和 Pin 捕获须覆盖新增时段。已完成一轮模拟时，末帧存档也允许更新数值后从头运行。本机直接写入参数包会保留未改动几何的标识，以便服务重连后仍能检查几何是否改变。

插件 1.0.69 使用面板指定的 CG 容差。新模拟使用同一套步进逻辑。此前动画模式会在低进度时额外执行最多两轮 Newton 迭代；本版已移除这项策略以及面板开关。

旧严格模式检查点可以继续使用。已按动画模式推进的会话可用原版本续算，或用本版重新传输并从头运行。普通启动和续算会读取旧会话的启动记录。单独复制出来的旧 State 文件本身没有保存动画模式；直接调用原生可执行文件恢复前，需要从原会话确认其来源。

## 历史实机参考（11.24）

同一 768 刚体高接触输入，CG 容差 0.01，模拟 10 秒并写满 241 帧。Windows RTX 4070 Ti SUPER 的 11.22、优化严格和动画整程时间分别为 292.845、135.649 和 127.819 秒。i5-13490F 的两次历史 11.22 测量为 784.400 和 1019.994 秒，优化严格和动画分别为 313.694 和 276.176 秒。密集接触后的链尾排列有可见差异。

独立 CUDA 点面 CCD 对照在同配方严格全程中将 157.327 秒降至 143.142 秒，节省 9.02%。这些数字来自配套 Windows CPU 和 SM89 CUDA 成品。不同后端、显卡和网格场景需按各自完整求解耗时评估。
