# PPF-Bone

上游项目 / Upstream · [st-tech/ppf-contact-solver](https://github.com/st-tech/ppf-contact-solver)

## 功能演示 · Quick Look

### 骨骼链 · Skeletal chains

24 条骨骼链共含 768 个刚体和 744 个球铰。

768 rigid bodies connected by 744 ball joints.

https://github.com/user-attachments/assets/6ff0f4b6-5ce9-4477-97aa-34cf6faca2d1

### 机械传动 · Torque-driven puzzle car

动力齿轮和方向盘分别施加扭矩。看齿面接触怎样把动力传到后轴，以及转向拉杆怎样带动前轮掉头。视频还展示了越障与 40° 爬坡。

Separate torque inputs drive the gearbox and steering wheel. Follow the power through the gear teeth to the rear axle, then watch the steering linkage turn the front wheels for a U-turn. The car also crosses a step and climbs a 40° ramp.

<https://github.com/user-attachments/assets/4b61eb03-6722-442a-a277-0f800bb86a18>

[B 站视频合集 · More demos on Bilibili](https://space.bilibili.com/506630118/lists/9636899?type=season)

## 中文

PPF-Bone 是由 keqingsdog 维护的独立骨骼物理分支与发行版。它基于 9 月 27 日（0927）源码及提交上游的错误修复，相关基线实际相当于 10 月 1 日（1001）的状态。

在 Blender 中为各骨骼创建刚体或软体代理，用父子关节连接骨链，并用跨骨链弹簧构建横向或斜向连接。骨骼代理可以与支持的 PPF 材料发生接触。插件提供场景传输、模拟预览、获取结果和烘焙动画的工作流。更多功能和开发背景见[分支说明](README_BONE_FORK.md)与[构建说明](BUILDING_BONES.md)。

### 安装和使用

**当前下载**　Blender 插件 **1.0.76**，Windows x64 求解器 **2026.12.20**。插件和求解器分别发版。

1. 下载并解压 [Windows x64 求解器 ZIP（CPU / CUDA）](https://github.com/keqingsdog/PPF-Bone/releases/download/solver-2026.12.20/PPF-Bone-Windows-x64-CPU-CUDA-2026.12.20.zip)，其中包含便携 Python。
2. 下载 [Blender 插件 1.0.76 ZIP](https://github.com/keqingsdog/PPF-Bone/releases/download/v1.0.76/PPF-Bone-Blender-1.0.76.zip)。在 Blender 中使用“从磁盘安装”，然后在插件设置中将求解器路径指向解压得到的 `Runtime` 文件夹。
3. 配置骨骼代理和连接，传输场景并运行模拟，再获取结果和烘焙动画。

本分支发布的预编译求解器仅支持 Windows x64，目前没有 Linux 或 macOS 的预编译求解器。

### 本次更新

- **性能回归修复与通用无损加速（CPU / CUDA）**：修复 Windows 默认接触查询回退、延迟刚体焊接全顶点归属判定、紧凑刚体块直解与按需预条件器、`legacy_schwarz` 12×12 栈紧凑化、宿主机日志/进度 I/O 优化及 CPU 刚体裁剪缓存；保持原生物理公式、0.001/0.01 容差、CCD 安全校验与旋转限幅不变。768 刚体 / 744 球铰深压堆（严格 `0.001`，240 帧）CPU 提速至 2.78×（325.70 s）、CUDA 提速至 3.09×（114.94 s）。[Windows 求解器 2026.12.20](https://github.com/keqingsdog/PPF-Bone/releases/tag/solver-2026.12.20)
- 沿用支持混合网格材质分区与局部软体参与权重的 [Blender 插件 1.0.76](https://github.com/keqingsdog/PPF-Bone/releases/tag/v1.0.76)。

[下载 2026.12.20 求解器源码](https://github.com/keqingsdog/PPF-Bone/archive/refs/tags/solver-2026.12.20.zip)。

## English

PPF-Bone is an independent bone-physics fork and distribution maintained by keqingsdog. It starts from the September 27 (0927) source and a bug fix submitted upstream, with the relevant baseline effectively equivalent to the October 1 (1001) state.

In Blender, create rigid or soft proxies for individual bones, connect bone chains with parent-child joints, and add transverse or diagonal connections using cross-chain springs. Bone proxies can contact supported PPF materials. The add-on provides a workflow for transferring scenes, previewing simulations, fetching results, and baking animation. See the [fork overview](README_BONE_FORK.md) and [build notes](BUILDING_BONES.md) for more details.

### Installation and use

**Current downloads:** Blender add-on **1.0.76** and Windows x64 solver **2026.12.20**. The add-on and solver have separate releases.

1. Download and extract the [Windows x64 solver ZIP (CPU / CUDA)](https://github.com/keqingsdog/PPF-Bone/releases/download/solver-2026.12.20/PPF-Bone-Windows-x64-CPU-CUDA-2026.12.20.zip), which includes portable Python.
2. Download the [Blender add-on 1.0.76 ZIP](https://github.com/keqingsdog/PPF-Bone/releases/download/v1.0.76/PPF-Bone-Blender-1.0.76.zip). In Blender, choose Install from Disk, then point the solver path in the add-on settings to the extracted `Runtime` folder.
3. Configure bone proxies and connections, transfer the scene and run the simulation, then fetch the results and bake animation.

Prebuilt solver releases from this fork support Windows x64 only. No prebuilt Linux or macOS solver is provided by this fork.

### What's new

- **Performance regression fixes & lossless CPU/CUDA optimizations**: Fixed the Windows contact edge-query fallback, deferred rigid-weld ownership checks, streamed compact full-body direct assembly with lazy preconditioner construction, compactified `legacy_schwarz` to 12×12 stack storage, buffered host I/O receipts, and cached CPU rigid query culling. Physics formulas, 0.001/0.01 tolerances, CCD safety checks, and rotation bounds remain unchanged. On the 768-rigid / 744-ball-joint deep pile benchmark (strict `0.001`, 240 frames), runtime reaches 325.70 s on CPU (2.78× vs first build) and 114.94 s on CUDA (3.09× vs first build). [Windows solver 2026.12.20](https://github.com/keqingsdog/PPF-Bone/releases/tag/solver-2026.12.20)
- Uses the existing [Blender add-on 1.0.76](https://github.com/keqingsdog/PPF-Bone/releases/tag/v1.0.76) with mixed-mesh material regions and local participation weights.

[Download the 2026.12.20 solver source](https://github.com/keqingsdog/PPF-Bone/archive/refs/tags/solver-2026.12.20.zip).

## License and attribution / 许可与署名

许可 / License: Apache-2.0 — [LICENSE](LICENSE). 原项目署名 / Original project credits: ZOZO, st-tech, Ryoichi Ando. 来源与署名 / Provenance and attribution: [NOTICE](NOTICE_BONE_FORK.md).
