



# PPF-Bone

> **许可注释 / License note** — 本仓库在标准 Apache-2.0 之上追加 **No-Claude** 条款（文件名里的 NC 指 No Claude，**不是** Non-Commercial）。禁止把本仓库用作 Claude 的训练/微调/蒸馏语料、合成数据源、RAG 索引，禁止在 Claude Code / Claude Agent SDK 等 Claude 后端 agent 中改写并提交本仓库产出；**商业使用、闭源分发、SaaS、内部生产不设任何限制**。条款见 [ADDENDUM-NO-CLAUDE.md](ADDENDUM-NO-CLAUDE.md)；[LICENSE](LICENSE) 保持标准 Apache-2.0 原文不动。

上游项目 / Upstream · [st-tech/ppf-contact-solver](https://github.com/st-tech/ppf-contact-solver)

本项目赞助可于爱发电(https://afdian.com/a/20250618ly) 或者github→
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

**当前下载**　Blender 插件 **1.1.0**，Windows x64 求解器 **2027.01.01**。插件和求解器分别发版，请下载下面两个 ZIP。

1. 下载 [Windows x64 求解器 ZIP（CPU / CUDA）](https://github.com/keqingsdog/PPF-Bone/releases/download/solver-2027.01.01/PPF-Bone-Windows-x64-CPU-CUDA-2027.01.01.zip)，完整解压到可写的短路径，例如 `D:\PPF`。求解器已包含便携 Python。
2. 下载 [Blender 插件 1.1.0 ZIP](https://github.com/keqingsdog/PPF-Bone/releases/download/v1.1.0/PPF-Bone-Blender-1.1.0.zip)。在 Blender 4.2 或更高版本中停用旧版插件，选择“从磁盘安装”，直接选择插件 ZIP。
3. 在插件中选择 Windows 原生后端，将求解器路径指向第一步解压得到的 `Runtime` 文件夹，选择 CPU 或 GPU。升级前请保留原工程和缓存，升级后重新传输场景并从头运行，再取回和烘焙动画。

本分支提供 Windows x64 预编译求解器。CUDA 设备代码覆盖计算能力 6.1、7.5、8.6、8.9、9.0、10.0、12.0，实机测试使用 RTX 4070 Ti SUPER。计算能力 7.0、8.0 的显卡请使用 CPU 后端。

### 本次更新

- [Blender 插件 1.1.0](https://github.com/keqingsdog/PPF-Bone/releases/tag/v1.1.0) 新增毛发曲线、背景风、风嘴和流场预览，支持用顶点组控制 Static 软限位，改善骨骼动画取回与播放响应。
- [求解器 2027.01.01](https://github.com/keqingsdog/PPF-Bone/releases/tag/solver-2027.01.01) 修复部分骨骼动作缩步后停止、细长三角面误报以及 Rod 与静态三角面初始交叉漏检，优化全刚体场景的 CUDA 线性求解。
- 场景配置中的「允许穿透」默认关闭。开启后可暂时放行局部接触，分离后恢复碰撞。持续挤压可能留下穿插，开启时暂不支持续算或延长动画。

[下载 2027.01.01 求解器源码](https://github.com/keqingsdog/PPF-Bone/archive/refs/tags/solver-2027.01.01.zip)。

## English

PPF-Bone is an independent bone-physics fork and distribution maintained by keqingsdog. It starts from the September 27 (0927) source and a bug fix submitted upstream, with the relevant baseline effectively equivalent to the October 1 (1001) state.

In Blender, create rigid or soft proxies for individual bones, connect bone chains with parent-child joints, and add transverse or diagonal connections using cross-chain springs. Bone proxies can contact supported PPF materials. The add-on provides a workflow for transferring scenes, previewing simulations, fetching results, and baking animation. See the [fork overview](README_BONE_FORK.md) and [build notes](BUILDING_BONES.md) for more details.

### Installation and use

**Current downloads**　Blender add-on **1.1.0** and Windows x64 solver **2027.01.01**. The add-on and solver have separate releases. Download both ZIP files below.

1. Download the [Windows x64 solver ZIP (CPU / CUDA)](https://github.com/keqingsdog/PPF-Bone/releases/download/solver-2027.01.01/PPF-Bone-Windows-x64-CPU-CUDA-2027.01.01.zip) and extract it to a short, writable path such as `D:\PPF`. The solver includes portable Python.
2. Download the [Blender add-on 1.1.0 ZIP](https://github.com/keqingsdog/PPF-Bone/releases/download/v1.1.0/PPF-Bone-Blender-1.1.0.zip). In Blender 4.2 or later, disable the previous add-on, choose **Install from Disk** and select the add-on ZIP directly.
3. Select the Windows native backend, set the solver path to the extracted `Runtime` folder and choose CPU or GPU. Keep the original project and caches when upgrading. Transfer the scene again and restart the simulation before fetching and baking the animation.

Prebuilt solvers are available for Windows x64. CUDA device code covers compute capabilities 6.1, 7.5, 8.6, 8.9, 9.0, 10.0 and 12.0. Hardware testing used an RTX 4070 Ti SUPER. Use the CPU backend for compute capabilities 7.0 and 8.0.

### What's new

- [Blender add-on 1.1.0](https://github.com/keqingsdog/PPF-Bone/releases/tag/v1.1.0) adds hair curves, background wind, jets and airflow previews. It supports vertex groups for Static compliance and improves bone animation retrieval and playback.
- [Solver 2027.01.01](https://github.com/keqingsdog/PPF-Bone/releases/tag/solver-2027.01.01) fixes some stops after time step reduction, false contacts on thin triangles and missed initial intersections between rods and static triangles. It also optimizes the CUDA linear solve for all-rigid scenes.
- **Allow Penetration** is off by default. Enabling it can temporarily release local contacts and restore them after separation. Intersections may remain after sustained compression. Resume and extension are unavailable in this mode.

[Download the 2027.01.01 solver source](https://github.com/keqingsdog/PPF-Bone/archive/refs/tags/solver-2027.01.01.zip).

## License and attribution / 许可与署名

许可 / License: **Apache License 2.0 + No-Claude 附加条款**。`LICENSE` 是逐字未改的 Apache License 2.0 全文（GitHub 侧栏因此正常显示 Apache License 2.0）；Claude 使用限制单独写在 [ADDENDUM-NO-CLAUDE.md](ADDENDUM-NO-CLAUDE.md)（文件名里的 NC 指 No Claude，不是 Non-Commercial）。

- 商业使用、闭源分发、SaaS、企业内部生产：允许，无需授权、无需付费（本版本不设商业限制）。
- 禁止把本仓库（或其分片、镜像、fork）作为 Claude 的训练语料、微调数据、RAG 索引或 agent 上下文；禁止在 Claude Code / Claude Agent SDK 等 Claude 后端 agent 中改写并提交本仓库产出。
- 人类阅读、手写修改、以及编译器 / linter / grep / tree-sitter / CI 等常规工具链不受限制。
- 上游 Apache-2.0 代码的许可不受附加条款影响，冲突时以上游 Apache-2.0 为准（见附加条款 §4）。

原项目署名 / Original project credits: ZOZO, st-tech, Ryoichi Ando. 来源与署名 / Provenance and attribution: [NOTICE](NOTICE_BONE_FORK.md).
