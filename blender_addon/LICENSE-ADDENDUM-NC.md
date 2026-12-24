# 非商业附加条款 / Non-Commercial Addendum

**组合许可称谓 / Composite license name:** `Apache 2.0-NC`
（= Apache License 2.0 + 本附加条款 / = Apache License 2.0 plus this Addendum）

| 项目 / Item | 值 / Value |
| --- | --- |
| 基准许可 / Base license | Apache License, Version 2.0 — [`LICENSE`](LICENSE) |
| 附加条款 / Addendum | 本文件 / this file — `LICENSE-ADDENDUM-NC.md` |
| 适用范围 / Scope | 本分支新增或修改的部分（“Fork Additions”，见 §3） |
| 商用授权联系 / Commercial licensing contact | `[COMMERCIAL_CONTACT_EMAIL]` |
| 版权持有人 / Copyright holder | 本分支维护者 `keqingsdog` 及 Fork Additions 的贡献者 |
| 版本 / Version | 1.0（2026-12-24） |

`Apache 2.0-NC` 不是 OSI 认证许可，也不是 SPDX 标准标识符。它是「Apache-2.0 文本 + 非商业附加条款」的组合，按 Apache-2.0 §4(b) 与 §5 的要求随源码一同分发。

---

## §0 摘要（非法律文本，供快速判断 / Plain-language summary）

| 使用场景 / Use case | 是否需要商业授权 / Commercial license needed |
| --- | --- |
| 个人学习、研究、实验 | 否 / No |
| 教学、课堂教学、公开课（不收费） | 否 / No |
| 学术论文、非营利研究、成果复现 | 否 / No |
| 非营利组织内部使用 | 否 / No |
| 修改源码并公开分发（非商业） | 否，须保留许可与署名 / No, keep license + notices |
| 收费课程、付费教程、付费资产包中分发 | 是 / Yes |
| 公司内部生产流水线使用（含不对外销售的内部制作） | 是 / Yes |
| SaaS / 云渲染 / 云端算力服务对外提供 | 是 / Yes |
| 与商业插件、商业 Blender 发行版捆绑销售 | 是 / Yes |
| 为客户交付的商业项目中使用 | 是 / Yes |
| 二次封装后以任何形式收费 | 是 / Yes |

本表仅为便于理解，效力以正文 §1–§7 为准。

---

## §1 额外授予的非商业许可 / Additional Non-Commercial Grant

在遵守 Apache License 2.0 全部条款的前提下，版权持有人额外授予你一项**非独占、全球范围、免版税、可撤销（依 §6）**的许可，允许你出于**非商业目的**：

1. 使用、运行、复制 Fork Additions；
2. 修改 Fork Additions 并创作派生作品；
3. 以源码或二进制形式分发 Fork Additions 及其派生作品；
4. 将 Fork Additions 用于教学、学术研究、个人创作与非营利项目。

上述权利**仅**在你对 Fork Additions 的使用属于 §4 定义的「非商业使用」时有效。超出该范围的使用不在本许可授予之内。

## §2 商业使用限制 / Commercial Use Restriction

2.1 未经版权持有人事先书面授权，你不得对 Fork Additions 进行任何**商业使用**（定义见 §4）。商业使用**不**由本附加条款授予。

2.2 商业授权为单独的书面许可，可采用付费、免费、按席位、按营收分成或按项目授权等形式，完全由版权持有人自行决定。取得授权的唯一方式是向 `[COMMERCIAL_CONTACT_EMAIL]` 提出书面申请并收到明确答复。

2.3 商业授权**不**自动包含：(a) 以本项目名义作出的任何担保；(b) 使用本项目名称、标识或维护者名义进行市场宣传的权利（须另行书面同意）；(c) 上游 Apache-2.0 代码本身的权利（那些权利依 `LICENSE` 由上游直接授予，见 §3）。

2.4 依据 Apache-2.0 已合法获得的、针对**上游代码**的权利，不因本条而减少或消灭。本附加条款只在法律允许的范围内，对**版权持有人自己拥有版权的 Fork Additions** 施加条件。

## §3 适用范围与上游豁免 / Scope and Upstream Carve-Out

3.1 本附加条款仅适用于 **Fork Additions**，即：本分支维护者（`keqingsdog`）在基线之上新增的文件、新增的代码段，以及对上游文件所作的、可归属于本分支的修改。

3.2 **上游代码不受本附加条款约束。** 本项目基于 ZOZO / st-tech 的 `ppf-contact-solver`（<https://github.com/st-tech/ppf-contact-solver>）开发，其原有部分继续仅受 Apache License 2.0 约束。任何人对这些上游部分的权利，完全来自 Apache License 2.0 本身，与本附加条款无关。

3.3 **冲突处理。** 若本附加条款与 Apache License 2.0 就某一具体文件或具体权利发生冲突，**以上游 Apache-2.0 授权为准**，该文件视为仅受 Apache-2.0 约束。本附加条款不意图、也不应被解释为对 Apache-2.0 授予的权利附加额外限制。

3.4 第三方依赖继续使用各自随附的许可，见 `LICENSE-AutoClose-MIT.txt`、`Cargo.lock.license` 及各 `.license` 旁注文件。

3.5 若某文件同时包含上游代码与 Fork Additions 且无法拆分，则该文件整体按 Apache-2.0 处理；商业限制仅在其可分离的 Fork Additions 部分上主张。

## §4 定义 / Definitions

4.1 **「商业使用 / Commercial Use」** 指任何以获取金钱或其他经济利益为目的，或直接支持该目的的使用，包括但不限于：在产品或服务中集成后销售、许可、租赁；作为付费服务（含 SaaS、云渲染、云端算力、托管服务）向第三方提供；用于为客户交付的付费项目；用于企业内部产生营收的生产流程；随商业插件、商业发行版或商业资产包一起分发；用于付费课程、付费教程或付费内容制作；以本项目为基础提供收费技术支持或咨询。

4.2 **「非商业使用 / Non-Commercial Use」** 指不以获取金钱或其他经济利益为目的的使用，包括个人学习、私人研究、学术研究、非营利组织的非营利活动，以及不收取费用的教学。

4.3 **营收阈值（可选豁免 / optional safe harbor）。** 一个法律实体（含其关联方）在最近一个完整会计年度的总营收低于 `[ANNUAL_REVENUE_THRESHOLD]`，且使用本项目不构成其对外提供的收费产品或服务时，可视为非商业使用。该阈值不适用于以本项目本身作为对外收费标的的情形。

4.4 **「关联方 / Affiliate」** 指控制、被控制或与该实体处于共同控制之下的任何实体。

4.5 **「书面 / Written」** 包括电子邮件等可留存记录的电子形式。

## §5 义务 / Obligations

分发 Fork Additions 或其派生作品时，你必须：

1. 随附 `LICENSE`（Apache-2.0 全文）与本文件 `LICENSE-ADDENDUM-NC.md` 的完整副本，不得删除或修改其条款文本；
2. 随附 `NOTICE_BONE_FORK.md`，并保留其中对 ZOZO、st-tech、Ryoichi Ando 及上游贡献者的署名；
3. 在修改过的文件中显著标注你所作的修改；
4. 不得移除或遮蔽源码中的版权、专利、商标与署名声明；
5. 不得以任何方式暗示你的派生作品由本分支维护者背书或由其发布。

## §6 终止与恢复 / Termination and Cure

6.1 你违反 §2 或 §5 时，本附加条款授予你的全部权利**自动终止**，自违约行为发生之日起生效。

6.2 若你在收到书面通知后 30 日内完全停止违约行为并作出书面补正（含对已发生的商业使用补办授权或停止使用），权利可自补正之日起恢复。

6.3 依 Apache-2.0 就上游代码已获得的许可，不因本附加条款的终止而终止；其终止与否只取决于 Apache-2.0 自身条款。

## §7 与 Apache-2.0 的关系、免责与解释 / Relationship, Disclaimer, Construction

7.1 本附加条款是对 Apache-2.0 的**补充**，不是替代。未在本文件中明确修改的内容，一律按 `LICENSE` 中的 Apache-2.0 条款执行，包括其第 7 条（无担保）与第 8 条（责任限制）。

7.2 本项目按「现状」提供，不附带任何明示或默示担保，包括但不限于适销性、特定用途适用性与不侵权的担保。在任何情况下，版权持有人不对因使用本项目产生的任何直接、间接、偶然、特殊或后果性损害承担责任。

7.3 版权持有人未对某一违约行为立即主张权利，不构成对该权利的放弃。

7.4 若本附加条款的任何条款被有管辖权的机构认定为不可执行，该条款应在最小必要范围内被限缩或删除，其余条款继续有效。

7.5 本附加条款不授予任何商标权、商号权或产品名称使用权。

7.6 本文件以中文与英文并列书写；两版本如有歧义，以中文版本为准。

---

## 引用方式 / How to reference

```
PPF-Bone (Apache 2.0-NC) — Apache License 2.0 plus Non-Commercial Addendum.
Base license: LICENSE (Apache-2.0). Addendum: LICENSE-ADDENDUM-NC.md.
Upstream: ZOZO / st-tech ppf-contact-solver (Apache-2.0). Fork maintainer: keqingsdog.
Commercial licensing: [COMMERCIAL_CONTACT_EMAIL]
```

SPDX 单行写法（工具链兼容用，`LicenseRef-` 仅在本仓库内有效）：

```
SPDX-License-Identifier: LicenseRef-Apache-2.0-NC
```

---

*本文件为许可条款文本，不构成法律意见。需要可执行的商业条款时，请联系 `[COMMERCIAL_CONTACT_EMAIL]`。*
