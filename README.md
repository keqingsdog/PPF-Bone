



# PPF-Bone

> **许可注释 / License note** — 本仓库在标准 Apache-2.0 之上追加 **No-Claude** 条款（文件名里的 NC 指 No Claude，**不是** Non-Commercial）。禁止把本仓库用作 Claude 的训练/微调/蒸馏语料、合成数据源、RAG 索引，禁止在 Claude Code / Claude Agent SDK 等 Claude 后端 agent 中改写并提交本仓库产出；**商业使用、闭源分发、SaaS、内部生产不设任何限制**。条款见 [ADDENDUM-NO-CLAUDE.md](ADDENDUM-NO-CLAUDE.md)；[LICENSE](LICENSE) 保持标准 Apache-2.0 原文不动。

上游项目 / Upstream · [st-tech/ppf-contact-solver](https://github.com/st-tech/ppf-contact-solver)

本项目赞助可于爱发电(https://afdian.com/a/20250618ly)或者github→
## 功能演示 · Quick Look

### 骨骼链 · Skeletal chains

24 条骨骼链共含 768 个刚体和 744 个球铰。

768 rigid bodies connected by 744 ball joints.

https://github.com/user-attachments/assets/0496bc09-6e9d-458d-bee0-cc0ffd84d75d

### 机械传动 · Torque-driven puzzle car

动力齿轮和方向盘分别施加扭矩。看齿面接触怎样把动力传到后轴，以及转向拉杆怎样带动前轮掉头。视频还展示了越障与 40° 爬坡。

Separate torque inputs drive the gearbox and steering wheel. Follow the power through the gear teeth to the rear axle, then watch the steering linkage turn the front wheels for a U-turn. The car also crosses a step and climbs a 40° ramp.

<https://github.com/user-attachments/assets/4b61eb03-6722-442a-a277-0f800bb86a18>

[B 站视频合集 · More demos on Bilibili](https://space.bilibili.com/506630118/lists/9636899?type=season)

## 中文

PPF-Bone 是由 keqingsdog 维护的独立骨骼物理分支与发行版。它基于 9 月 27 日（0927）源码及提交上游的错误修复，相关基线实际相当于 10 月 1 日（1001）的状态。

在 Blender 中为各骨骼创建刚体或软体代理，用父子关节连接骨链，并用跨骨链弹簧构建横向或斜向连接。骨骼代理可以与支持的 PPF 材料发生接触。插件提供场景传输、模拟预览、获取结果和烘焙动画的工作流。更多功能和开发背景见[分支说明](README_BONE_FORK.md)与[构建说明](BUILDING_BONES.md)。

### 安装和使用

**PPF-Bone 1.1.0 · 20270101**　Windows x64，Blender 4.2 起。第一次安装请下载 [CPU + CUDA 整包](https://github.com/keqingsdog/PPF-Bone/releases/download/v1.1.0/PPF-Bone-1.1.0-20270101-CPU-CUDA.zip)，内含插件和便携运行环境。

1. 完整解压到可写的新文件夹。保留原工程和旧缓存。
2. 双击 `Start-PPF-CPU.cmd` 或 `Start-PPF-CUDA.cmd` 启动。两个入口分别使用独立的 Blender 配置。
3. 如果要沿用日常 Blender 配置，请先停用旧版插件，从磁盘安装整包内的[独立插件 ZIP](https://github.com/keqingsdog/PPF-Bone/releases/download/v1.1.0/PPF-Bone-SHOWER1-Blender-1.1.0-20270101.zip)，选择 Windows 原生后端，求解器路径指向整包内的 `Runtime`。
4. 重新传输场景并从头运行。先检查接触密集的帧和末帧，再烘焙动画。

### 1.1.0 更新

- Rod 组支持毛发曲线。可设置背景风和风嘴，取回空气速度场。
- Static 软限位可按顶点组控制退让范围。接触距离可以按物体尺寸计算。
- 改善骨骼动画取回与预览响应，增加本机同名工程缓存保护，修复部分缩步中止及碰撞判断错误。
- 默认保持严格接触约束。勾选「允许穿透」后，求解器遇到卡点可暂时放行局部接触，分离后恢复碰撞。持续挤压可能留下穿插，恢复碰撞也不保证物体回到原来一侧。该模式暂不支持续算和延长动画。

本次提供 Windows x64 预编译包。CUDA 包含计算能力 6.1、7.5、8.6、8.9、9.0、10.0、12.0 的设备代码，实机验证使用 RTX 4070 Ti SUPER。计算能力 7.0 或 8.0 的显卡请使用 CPU 入口。详见 [1.1.0 发布说明](RELEASE_1.1.0.md)。

## English

PPF-Bone is an independent bone-physics fork and distribution maintained by keqingsdog. It starts from the September 27 (0927) source and a bug fix submitted upstream, with the relevant baseline effectively equivalent to the October 1 (1001) state.

In Blender, create rigid or soft proxies for individual bones, connect bone chains with parent-child joints, and add transverse or diagonal connections using cross-chain springs. Bone proxies can contact supported PPF materials. The add-on provides a workflow for transferring scenes, previewing simulations, fetching results, and baking animation. See the [fork overview](README_BONE_FORK.md) and [build notes](BUILDING_BONES.md) for more details.

### Installation and use

**PPF-Bone 1.1.0 · 20270101** supports Blender 4.2 and later. The [Windows x64 CPU + CUDA bundle](https://github.com/keqingsdog/PPF-Bone/releases/download/v1.1.0/PPF-Bone-1.1.0-20270101-CPU-CUDA.zip) includes the add-on and portable runtime.

1. Extract the entire bundle into a new writable directory. Keep your original project and caches.
2. Run `Start-PPF-CPU.cmd` or `Start-PPF-CUDA.cmd`. Each launcher uses its own Blender profile.
3. To keep using your existing Blender profile, disable the previous add-on, install the [add-on ZIP](https://github.com/keqingsdog/PPF-Bone/releases/download/v1.1.0/PPF-Bone-SHOWER1-Blender-1.1.0-20270101.zip) from disk and point the Windows native backend to the bundle's `Runtime` directory.
4. Transfer the scene again and start from the beginning. Inspect contact-heavy frames and the final frame before baking.

### What's new in 1.1.0

- Simulate hair guides with the Rod group. Add wind or jets and inspect the air velocity field.
- Control Static compliance with a vertex group and choose per-object contact distances.
- Improvements to bone animation retrieval and preview, local cache ownership checks, collision tests and time step handling.
- Strict contact constraints remain the default. The optional penetration setting can temporarily release local contacts and restore them after separation. Intersections or a change of side may remain. Resume and extension are unavailable in that mode.

The Windows build includes CUDA device code for compute capabilities 6.1, 7.5, 8.6, 8.9, 9.0, 10.0 and 12.0. Hardware testing used an RTX 4070 Ti SUPER. Use the CPU launcher on 7.0 and 8.0 devices.

## License and attribution / 许可与署名

许可 / License: **Apache License 2.0 + No-Claude 附加条款**。`LICENSE` 是逐字未改的 Apache License 2.0 全文（GitHub 侧栏因此正常显示 Apache License 2.0）；Claude 使用限制单独写在 [ADDENDUM-NO-CLAUDE.md](ADDENDUM-NO-CLAUDE.md)（文件名里的 NC 指 No Claude，不是 Non-Commercial）。

- 商业使用、闭源分发、SaaS、企业内部生产：允许，无需授权、无需付费（本版本不设商业限制）。
- 禁止把本仓库（或其分片、镜像、fork）作为 Claude 的训练语料、微调数据、RAG 索引或 agent 上下文；禁止在 Claude Code / Claude Agent SDK 等 Claude 后端 agent 中改写并提交本仓库产出。
- 人类阅读、手写修改、以及编译器 / linter / grep / tree-sitter / CI 等常规工具链不受限制。
- 上游 Apache-2.0 代码的许可不受附加条款影响，冲突时以上游 Apache-2.0 为准（见附加条款 §4）。

原项目署名 / Original project credits: ZOZO, st-tech, Ryoichi Ando. 来源与署名 / Provenance and attribution: [NOTICE](NOTICE_BONE_FORK.md).
