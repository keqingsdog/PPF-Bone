# PPF-Bone

上游项目 / Upstream · [st-tech/ppf-contact-solver](https://github.com/st-tech/ppf-contact-solver)

## 功能演示 · Quick Look

### 骨骼链 · Skeletal chains

24 条骨骼链共含 768 个刚体和 744 个球铰。画面来自 11 月 24 日版本的 CPU 与 CUDA 实算。

The November 24 build simulates 24 articulated chains on CPU and CUDA, with 768 rigid bodies connected by 744 ball joints.

<https://github.com/user-attachments/assets/9c51263d-8b3a-4505-9f6c-ac686f36304e>

### 机械传动 · Torque-driven puzzle car

动力齿轮和方向盘分别施加扭矩。看齿面接触怎样把动力传到后轴，以及转向拉杆怎样带动前轮掉头。视频还展示了越障与 40° 爬坡。

Separate torque inputs drive the gearbox and steering wheel. Follow the power through the gear teeth to the rear axle, then watch the steering linkage turn the front wheels for a U-turn. The car also crosses a step and climbs a 40° ramp.

<https://github.com/user-attachments/assets/4b61eb03-6722-442a-a277-0f800bb86a18>

[B 站视频合集 · More demos on Bilibili](https://space.bilibili.com/506630118/lists/9636899?type=season)

## 中文

PPF-Bone 是由 keqingsdog 维护的独立骨骼物理分支与发行版。它基于 9 月 27 日（0927）源码及提交上游的错误修复，相关基线实际相当于 10 月 1 日（1001）的状态。

在 Blender 中为各骨骼创建刚体或软体代理，用父子关节连接骨链，并用跨骨链弹簧构建横向或斜向连接。骨骼代理可以与支持的 PPF 材料发生接触。插件提供场景传输、模拟预览、获取结果和烘焙动画的工作流。更多功能和开发背景见[分支说明](README_BONE_FORK.md)与[构建说明](BUILDING_BONES.md)。

### 安装和使用

**当前下载**　Blender 插件 **1.0.75**，Windows x64 求解器 **2026.12.07**。插件和求解器分别发版。

1. 下载并解压 [Windows x64 求解器 ZIP（CPU / CUDA）](https://github.com/keqingsdog/PPF-Bone/releases/download/solver-2026.12.07/PPF-Bone-Windows-CPU-CUDA-2026.12.07.zip)，其中包含便携 Python。
2. 下载 [Blender 插件 1.0.75 ZIP](https://github.com/keqingsdog/PPF-Bone/releases/download/v1.0.75/PPF-Bone-Blender-1.0.75.zip)。在 Blender 中使用“从磁盘安装”，然后在插件设置中将求解器路径指向解压得到的 `blender_runtime_g_d2` 文件夹。
3. 配置骨骼代理和连接，传输场景并运行模拟，再获取结果和烘焙动画。

本分支发布的预编译求解器仅支持 Windows x64，目前没有 Linux 或 macOS 的预编译求解器。

### 本次更新

- 每个 PDRD 刚体都可选择力驱动、强制关键帧或关键帧弹簧。推力和扭矩的六个分量可分别打键。强制模式只控制打键通道，弹簧模式通过刚度和阻尼追踪目标，受阻时允许偏离。驱动可参考物体或骨骼，曲线可与骨骼动画一键捕获。动力学组列表新增与视口双向同步选择的开关。[Blender 插件 1.0.75](https://github.com/keqingsdog/PPF-Bone/releases/tag/v1.0.75)
- Windows CPU 和 CUDA 支持上述驱动。求解器采用上游刚体姿态拟合和接触时的转角限制，减轻复杂接触中的刚体拉长，并改进中间帧的刚体姿态插值。修正点与三角面内部接触时可能出现的额外切向力。[Windows 求解器 2026.12.07](https://github.com/keqingsdog/PPF-Bone/releases/tag/solver-2026.12.07)

[下载 2026.12.07 求解器源码](https://github.com/keqingsdog/PPF-Bone/archive/refs/tags/solver-2026.12.07.zip)。

## English

PPF-Bone is an independent bone-physics fork and distribution maintained by keqingsdog. It starts from the September 27 (0927) source and a bug fix submitted upstream, with the relevant baseline effectively equivalent to the October 1 (1001) state.

In Blender, create rigid or soft proxies for individual bones, connect bone chains with parent-child joints, and add transverse or diagonal connections using cross-chain springs. Bone proxies can contact supported PPF materials. The add-on provides a workflow for transferring scenes, previewing simulations, fetching results, and baking animation. See the [fork overview](README_BONE_FORK.md) and [build notes](BUILDING_BONES.md) for more details.

### Installation and use

**Current downloads:** Blender add-on **1.0.75** and Windows x64 solver **2026.12.07**. The add-on and solver have separate releases.

1. Download and extract the [Windows x64 solver ZIP (CPU / CUDA)](https://github.com/keqingsdog/PPF-Bone/releases/download/solver-2026.12.07/PPF-Bone-Windows-CPU-CUDA-2026.12.07.zip), which includes portable Python.
2. Download the [Blender add-on 1.0.75 ZIP](https://github.com/keqingsdog/PPF-Bone/releases/download/v1.0.75/PPF-Bone-Blender-1.0.75.zip). In Blender, choose Install from Disk, then point the solver path in the add-on settings to the extracted `blender_runtime_g_d2` folder.
3. Configure bone proxies and connections, transfer the scene and run the simulation, then fetch the results and bake animation.

Prebuilt solver releases from this fork support Windows x64 only. No prebuilt Linux or macOS solver is provided by this fork.

### What's new

- Each PDRD body can use Force Drive, Forced Keyframes or Keyframe Spring. Key force and torque on all six components individually. Forced Keyframes constrain only the keyed channels. Springs track the targets with stiffness and damping and can yield under load. Drives can reference objects or bones and share one capture pass with bone animation. Group lists can sync selection with the viewport in either direction. [Blender add-on 1.0.75](https://github.com/keqingsdog/PPF-Bone/releases/tag/v1.0.75)
- The Windows CPU and CUDA solvers support these drive modes. The upstream rigid-pose fit and contact rotation limit reduce stretching in dense contact, and intermediate frames now interpolate rigid poses. The solver also corrects spurious tangential forces in point-to-triangle interior contact. [Windows solver 2026.12.07](https://github.com/keqingsdog/PPF-Bone/releases/tag/solver-2026.12.07)

[Download the 2026.12.07 solver source](https://github.com/keqingsdog/PPF-Bone/archive/refs/tags/solver-2026.12.07.zip).

## License and attribution / 许可与署名

许可 / License: Apache-2.0 — [LICENSE](LICENSE). 原项目署名 / Original project credits: ZOZO, st-tech, Ryoichi Ando. 来源与署名 / Provenance and attribution: [NOTICE](NOTICE_BONE_FORK.md).
