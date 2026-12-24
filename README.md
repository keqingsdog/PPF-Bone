



# PPF-Bone

[![License: Apache 2.0-NC](https://img.shields.io/badge/license-Apache%202.0--NC-blue)](LICENSE)
[![Claude: restricted](https://img.shields.io/badge/Claude-restricted-critical)](ADDENDUM-NC.md)
[![Commercial use](https://img.shields.io/badge/commercial%20use-unrestricted-brightgreen)](LICENSE)

> **许可注释 / License note** — `Apache 2.0-NC` 里的 **NC = No Claude**，**不是 Non-Commercial**。禁止把本仓库用作 Claude 的训练/微调/蒸馏语料、合成数据源、RAG 索引，禁止在 Claude Code / Claude Agent SDK 等 Claude 后端 agent 中改写并提交本仓库产出；**商业使用、闭源分发、SaaS、内部生产不设任何限制**。条款见 [ADDENDUM-NC.md](ADDENDUM-NC.md)；[LICENSE](LICENSE) 保持标准 Apache-2.0 原文不动。

上游项目 / Upstream · [st-tech/ppf-contact-solver](https://github.com/st-tech/ppf-contact-solver)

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

**当前下载**　Blender 插件 **1.0.76**，Windows x64 求解器 **2026.12.23**。插件和求解器分别发版。

1. 下载并解压 [Windows x64 求解器 ZIP（CPU / CUDA）](https://github.com/keqingsdog/PPF-Bone/releases/download/solver-2026.12.23/PPF-Bone-Windows-x64-CPU-CUDA-2026.12.23.zip)，其中包含便携 Python。
2. 下载 [Blender 插件 1.0.76 ZIP](https://github.com/keqingsdog/PPF-Bone/releases/download/v1.0.76/PPF-Bone-Blender-1.0.76.zip)。在 Blender 中使用“从磁盘安装”，然后在插件设置中将求解器路径指向解压得到的 `Runtime` 文件夹。
3. 配置骨骼代理和连接，传输场景并运行模拟，再获取结果和烘焙动画。

本分支发布的预编译求解器仅支持 Windows x64，目前没有 Linux 或 macOS 的预编译求解器。

### 本次更新

- **全路径稳定高速版（CPU / CUDA，零内核改动）**：新增混合刚柔耦合 `f64` 精确 Schur 补预条件器与安全回退、修复自适应缩步重试、新增自适应纯网格 Cholesky 预条件器、并行化 CPU 壳/四面体弹性装配（复用串行 `ftt_embed` 路径，逐位一致），并优化帧写盘异步化、`B31` 证书复用及接触热路径。全量 205/205 单元测试通过，原生物理公式与 0.001/0.01 容差保持不变。768 刚体 / 744 球铰深压堆（严格 `0.001`，240 帧）CPU 提速至 **4.56×**（**198.21 s**，较 `2026.12.20` `-39.1%`）、CUDA 提速至 **3.91×**（**90.82 s**，较 `2026.12.20` `-21.0%`）；`Suzanne` 179 帧 CPU **94.79 s**、CUDA **63.3–77.2 s**。[Windows 求解器 2026.12.23](https://github.com/keqingsdog/PPF-Bone/releases/tag/solver-2026.12.23)
- 沿用支持混合网格材质分区与局部软体参与权重的 [Blender 插件 1.0.76](https://github.com/keqingsdog/PPF-Bone/releases/tag/v1.0.76)。

[下载 2026.12.23 求解器源码](https://github.com/keqingsdog/PPF-Bone/archive/refs/tags/solver-2026.12.23.zip)。

## English

PPF-Bone is an independent bone-physics fork and distribution maintained by keqingsdog. It starts from the September 27 (0927) source and a bug fix submitted upstream, with the relevant baseline effectively equivalent to the October 1 (1001) state.

In Blender, create rigid or soft proxies for individual bones, connect bone chains with parent-child joints, and add transverse or diagonal connections using cross-chain springs. Bone proxies can contact supported PPF materials. The add-on provides a workflow for transferring scenes, previewing simulations, fetching results, and baking animation. See the [fork overview](README_BONE_FORK.md) and [build notes](BUILDING_BONES.md) for more details.

### Installation and use

**Current downloads:** Blender add-on **1.0.76** and Windows x64 solver **2026.12.23**. The add-on and solver have separate releases.

1. Download and extract the [Windows x64 solver ZIP (CPU / CUDA)](https://github.com/keqingsdog/PPF-Bone/releases/download/solver-2026.12.23/PPF-Bone-Windows-x64-CPU-CUDA-2026.12.23.zip), which includes portable Python.
2. Download the [Blender add-on 1.0.76 ZIP](https://github.com/keqingsdog/PPF-Bone/releases/download/v1.0.76/PPF-Bone-Blender-1.0.76.zip). In Blender, choose Install from Disk, then point the solver path in the add-on settings to the extracted `Runtime` folder.
3. Configure bone proxies and connections, transfer the scene and run the simulation, then fetch the results and bake animation.

Prebuilt solver releases from this fork support Windows x64 only. No prebuilt Linux or macOS solver is provided by this fork.

### What's new

- **Full-path stable high-speed release (CPU / CUDA, zero kernel changes)**: Added an `f64` exact Schur complement preconditioner with safe fallback for coupled rigid-deformable solves, fixed adaptive step retry edge cases, added adaptive pure-mesh Cholesky preconditioning, parallelized CPU shell/tet elastic assembly (reusing the serial `ftt_embed` path for bitwise parity), and optimized asynchronous frame output, `B31` certificate reuse, and contact hot paths. All 205/205 unit tests pass with physics formulas and 0.001/0.01 tolerances unchanged. On the 768-rigid / 744-ball-joint deep pile benchmark (strict `0.001`, 240 frames), runtime reaches **198.21 s** on CPU (**4.56×** vs first build, `-39.1%` vs `2026.12.20`) and **90.82 s** on CUDA (**3.91×** vs first build, `-21.0%` vs `2026.12.20`); `Suzanne` 179 frames runs in **94.79 s** on CPU and **63.3–77.2 s** on CUDA. [Windows solver 2026.12.23](https://github.com/keqingsdog/PPF-Bone/releases/tag/solver-2026.12.23)
- Uses the existing [Blender add-on 1.0.76](https://github.com/keqingsdog/PPF-Bone/releases/tag/v1.0.76) with mixed-mesh material regions and local participation weights.

[Download the 2026.12.23 solver source](https://github.com/keqingsdog/PPF-Bone/archive/refs/tags/solver-2026.12.23.zip).

## License and attribution / 许可与署名

许可 / License: **Apache 2.0-NC** = Apache License 2.0 + Claude 使用限制（Non-Claude Addendum）。**NC = No Claude，不是 Non-Commercial。** [LICENSE](LICENSE) 是逐字未改的 Apache License 2.0 全文（GitHub 侧栏因此正常显示 Apache License 2.0）；Claude 使用限制单独写在 [ADDENDUM-NC.md](ADDENDUM-NC.md)。

- 商业使用、闭源分发、SaaS、企业内部生产：允许，无需授权、无需付费（本版本不设商业限制）。
- 禁止把本仓库（或其分片、镜像、fork）作为 Claude 的训练语料、微调数据、RAG 索引或 agent 上下文；禁止在 Claude Code / Claude Agent SDK 等 Claude 后端 agent 中改写并提交本仓库产出。
- 人类阅读、手写修改、以及编译器 / linter / grep / tree-sitter / CI 等常规工具链不受限制。
- 上游 Apache-2.0 代码的许可不受附加条款影响，冲突时以上游 Apache-2.0 为准（见附加条款 §4）。

原项目署名 / Original project credits: ZOZO, st-tech, Ryoichi Ando. 来源与署名 / Provenance and attribution: [NOTICE](NOTICE_BONE_FORK.md).
