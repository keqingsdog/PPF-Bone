# Claude 使用限制附加条款 / No-Claude Addendum

**许可 / License:** Apache License 2.0 + 本附加条款（No-Claude Addendum） / Apache-2.0 plus this No-Claude Addendum
**文件名中的 NC / The NC in this filename:** 指 **No Claude**（限制 Claude 使用），**不是** Non-Commercial。全文不设任何商业限制。

| 项目 / Item | 值 / Value |
| --- | --- |
| 基准许可 / Base license | Apache License, Version 2.0，`LICENSE` 为逐字未改的原文 / verbatim, unmodified |
| 附加条款 / Addendum | 本文件 / this file — `ADDENDUM-NO-CLAUDE.md` |
| 适用范围 / Scope | 本分支新增或修改的部分（"Fork Additions"，见 §4） |
| 商业限制 / Commercial restriction | **无**（v2.0 已撤销 v1.0 的非商业条款，见 §8） |
| 版本 / Version | 2.0（2026-12-24），取代 v1.0 Non-Commercial 版 |

「Apache-2.0 + No-Claude 附加条款」这一组合不是 OSI 认证许可，也不是 SPDX 标准标识符；它按 Apache-2.0 §4(b) 与 §5 的要求随源码一同分发。

---

## §0 摘要（非法律文本，供快速判断 / Plain-language summary）

| 使用场景 / Use case | 状态 / Status |
| --- | --- |
| 人类阅读、学习、手写修改、抄写思路 | 允许 / Permitted |
| 商业化、闭源分发、SaaS、企业内部生产使用 | 允许（本版本无商业限制）/ Permitted |
| 用 Claude 训练、继续预训练、微调、蒸馏 | 禁止 / Prohibited |
| 用 Claude 批量生成训练语料（self-instruct / 合成数据） | 禁止 / Prohibited |
| 把本仓库内容做 RAG、向量库、长上下文注入给 Claude | 禁止 / Prohibited |
| 用 Claude Code / Claude Agent SDK / Claude 后端 agent 打开本仓库并提交其产出 | 禁止 / Prohibited |
| 用 Claude 翻译文档、写测试、写注释后合并进本仓库或派生作品 | 禁止 / Prohibited |
| 人类问 Claude 通用编程概念（未把本作品内容作为输入） | 允许 / Permitted |
| 编译器、linter、静态分析、CI、grep / ripgrep / tree-sitter | 允许 / Permitted |
| 其它非 Claude 的模型或工具 | 本条款不限制（如需扩大见 §6）/ Not restricted here |

本表仅为便于理解，效力以 §1–§7 正文为准。

---

## §1 定义 / Definitions

1.1 **「Claude」** 指 Anthropic PBC 提供或衍生的 Claude 系列模型与相关产品，包括但不限于：Claude 3 / 3.5 / 3.7 / 4 / 4.1 及后续版本（Opus、Sonnet、Haiku 各档），Anthropic API 与 Claude Platform，Claude Code（CLI / IDE 集成），Claude Agent SDK，Claude Desktop 与浏览器扩展，Claude in Slack / Excel / Chrome 等客户端，以及任何**以 Claude 模型为基座**的微调、蒸馏、合并、量化、提示封装、代理转发或"换皮"服务。

1.2 **「对本作品的使用」** 指以任何方式把本作品的源码、注释、文档、示例、测试、构建脚本、提交历史或发布产物作为输入提供给 Claude，包括作为训练语料、微调数据、检索索引、上下文窗口内容、系统提示中的参考材料。

1.3 **「实质等同」** 指通过重命名标识符、拆分成小片段、转译成伪代码、嵌入向量库、转交给以 Claude 为后端的中间服务等手法，达成本条款明令禁止的效果。

1.4 **「Fork Additions」** 指本分支维护者（`keqingsdog`）在基线之上新增的文件、新增的代码段，以及可归属于本分支的修改。

## §2 禁止的使用 / Prohibited Uses

未经版权持有人事先书面许可，你不得对本作品的 Fork Additions 实施下列任何行为：

2.1 **训练**：用于预训练、继续预训练、监督微调、LoRA / QLoRA / 全参微调、蒸馏、ReST / RLHF / RLAIF / DPO 等任何训练或对齐流程。

2.2 **语料生成**：用于合成训练数据管线（self-instruct、Evol-Instruct、模型 judge 打分、数据清洗与标注）。

2.3 **检索注入**：把本作品切块入库，做 RAG、向量检索、代码索引、长上下文注入，使 Claude 在生成时读取或引用本作品。

2.4 **Agent 直接改写**：在 Claude Code、Claude Agent SDK、或任何以 Claude 为推理后端的编码 agent 中打开本仓库（或其分片、镜像、fork），并提交、合并、发布由其产出或大幅改写的代码、文档、测试。

2.5 **规避**：不得以 §1.3 所述"实质等同"方式规避 2.1–2.4；判断标准是实际效果，不是实现手段。

2.6 不得移除、遮蔽、改写本文件，或在本作品的派生作品中删除本条限制（Apache-2.0 §4(b) 的 NOTICE 保留义务独立适用）。

## §3 明确允许 / Explicitly Permitted

3.1 人类开发者阅读、理解、手写修改、重构、调试本作品，包括照着代码自己敲一遍。

3.2 人类向 Claude 询问**通用**编程概念、API 用法、数学推导，前提是未把本作品的代码、注释、文档作为输入。产出若与本作品实质相似，仍受 §2 约束。

3.3 商业使用、闭源分发、SaaS、云渲染、客户交付项目、企业内部生产流水线 —— **本版本不设商业限制**，无需单独授权、无需付费、无需联系维护者。

3.4 常规工具链：编译器、解释器、linter、formatter、类型检查、静态分析、模糊测试、CI、`grep` / `ripgrep` / `tree-sitter` / `ctags` 等索引与检索工具。

3.5 学术研究中对本作品的行为评测、性能复现、形式化验证（不涉及 §2 的训练与语料用途）。

## §4 范围、上游豁免与冲突 / Scope, Upstream Carve-Out, Conflicts

4.1 本附加条款**仅**适用于 Fork Additions。

4.2 **上游代码不受约束。** 本项目基于 ZOZO / st-tech 的 `ppf-contact-solver`（<https://github.com/st-tech/ppf-contact-solver>）开发，其原有部分继续仅受 Apache License 2.0 约束。任何人对这些上游部分的权利完全来自 Apache License 2.0。

4.3 **冲突处理。** 若本附加条款与 Apache License 2.0 就某一具体文件或具体权利冲突，**以上游 Apache-2.0 授权为准**，该文件视为仅受 Apache-2.0 约束；本附加条款不意图、也不应被解释为对 Apache-2.0 已授予的权利附加额外限制。

4.4 无法拆分上游与本分支改动的混合文件，整体按 Apache-2.0 处理；限制仅在其可分离的 Fork Additions 部分上主张。

4.5 历史事实不受影响：本仓库部分源码的文件头标注 `Code: Claude Code and Codex`，那是既成署名与生成记录，本条款只管**今后的使用**，不追溯已存在的产出，也不否认该署名。

4.6 `LICENSE` 不含本附加条款，保持标准 Apache-2.0 原文，以便 GitHub 等平台正常识别；读者须同时阅读本文件，二者共同构成项目许可。本文件与 Apache-2.0 冲突时，以 Apache-2.0 为准（§4.3）。

4.7 第三方依赖继续使用各自随附许可，见 `LICENSE-AutoClose-MIT.txt`、`Cargo.lock.license` 及各 `.license` 旁注。

## §5 终止与恢复 / Termination and Cure

5.1 你违反 §2 时，本附加条款授予你的全部权利**自动终止**，自违约发生之日起生效。

5.2 若你在收到书面通知后 30 日内完全停止违约行为、删除由违约使用产生的衍生内容（含已入库的训练数据、索引与 agent 提交记录），并作出书面补正，权利自补正之日起恢复。

5.3 终止本附加条款不终止你依 Apache-2.0 就**上游代码**已取得的许可；后者的存续只取决于 Apache-2.0 自身条款。

## §6 可选扩展：限制一切生成式模型 / Optional Extension

默认**不启用**。若你希望把限制从 Claude 扩展到所有生成式 AI（含 GPT、Gemini、Llama、Qwen、DeepSeek 及后续模型），在本文件中取消下面引用块的注释即可，使 §1.1 的「Claude」定义扩展为「生成式模型」：

> <!-- 取消注释即生效 / uncomment to activate
> 1.1-EXT 「Claude」在本文件中指：任何基于大规模神经网络、以文本或代码为输出的生成式模型及其服务，包括 Claude、GPT、Gemini、Llama、Qwen、DeepSeek、Mistral 及后续同类模型，以及以它们为基座的微调、蒸馏、合并、代理封装系统。
> -->

本条款的默认形态**只限制 Claude**；这一点是刻意设计，不是遗漏。

## §7 免责、解释与语言 / Disclaimer, Construction, Language

7.1 本附加条款是对 Apache-2.0 的**补充**，不是替代。未明确修改的内容一律按 `LICENSE` 执行，包括其第 7 条（无担保）与第 8 条（责任限制）。

7.2 本项目按「现状」提供，不附带任何明示或默示担保。版权持有人不对因使用本项目产生的任何直接、间接、偶然、特殊或后果性损害承担责任。

7.3 未立即主张某一违约行为不构成对该权利的放弃。

7.4 任何条款被认定不可执行时，该条款在最小必要范围内限缩或删除，其余条款继续有效。

7.5 本文件不授予商标权、商号权或产品名称使用权。

7.6 中英并写，歧义时以中文版本为准。

## §8 与 v1.0 的关系 / Supersession

8.1 本文件 v2.0 **取代** 2026-12-24 早前发布的 v1.0「Non-Commercial」版本。**v1.0 的非商业限制自本版本起撤销**，商业使用重新回到 Apache-2.0 的自由状态。

8.2 已依 v1.0 取得书面商业授权的使用方，其授权继续有效，不因本条而失效。

8.3 已依 v1.0 的 NC 条款被拒绝或已停止的商业使用，自本版本起可依 Apache-2.0 恢复使用，无需重新申请。

---

## 引用方式 / How to reference

```
PPF-Bone — Apache License 2.0 plus No-Claude Addendum (file name: ADDENDUM-NO-CLAUDE.md).
NC = No Claude (Claude usage restricted), NOT Non-Commercial.
Base license: LICENSE (Apache-2.0). Addendum: ADDENDUM-NO-CLAUDE.md (NC = No Claude).
Upstream: ZOZO / st-tech ppf-contact-solver (Apache-2.0). Fork maintainer: keqingsdog.
```

SPDX 单行写法（工具链兼容用，`LicenseRef-` 仅在本仓库内有效）：

```
SPDX-License-Identifier: LicenseRef-No-Claude-Addendum
```
