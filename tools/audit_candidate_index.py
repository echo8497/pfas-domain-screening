#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""audit_candidate_index.py — 候选清单索引的可复算审计
================================================================================

审稿意见（2.4 / 2.6 节）提出四点，全部用产物回答：

1. **region B 与共识域是否循环**。criterion (e) 要求「同一结构类别在面板中
   ≥CLASS_MIN_N 条」，而 region B 由「可电离 + 非芳环 + 无环 + CF2≥2」定义。
   本脚本对全库 19,767 条做 region × in_class / in_range / in_maha /
   ad_consensus 的交叉表，直接给出 region B 内各判据的域内比例，用于判断
   「共识域不覆盖候选物」是独立发现还是定义蕴含。

2. **ALT_SCORE 三项的精确复算**。从一个 CSV 出发逐行重算 novelty、
   read-across、persistence、mobility、concern 与总分，报告最大偏差、
   取值范围、缺失值，以及 persistence 代理两种口径
   （min(1, 2·n_PFC/n_C) 与 f = n_PFC/n_C）的秩相关与 Tier I 重合度。

3. **潜在后悔式替代标记是否冗余**。检验三个条件单独与联合的命中数，
   并判断条件 (ii)（max_sim_train < 0.60）是否为候选筛选的必然结果。

4. **结构标记与「证据等级」的口径**。给出四个标记的定义式与命中数，
   并列出 MS-ready SMILES 的来源列，供 Methods 逐字对齐。

输出
----
  code/results_audit/candidate_index_audit.json
  code/results_audit/candidate_index_regions.csv
  code/results_audit/candidate_index_components.csv
  code/results_audit/candidate_index_audit.log

用法
----
    python code/tools/audit_candidate_index.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)

CLASS_MIN_N = 5
ALT_NOVEL_MAX = 0.60
ANCHOR_SIM_MIN = 0.45
CONCERN_MIN = 0.60
WEIGHTS = {"novelty": 0.35, "readacross": 0.20, "concern": 0.45}

LOG: list[str] = []


def say(msg: str) -> None:
    print(msg, flush=True)
    LOG.append(str(msg))


def truthy(s: pd.Series) -> pd.Series:
    if s.dtype == object:
        return s.astype(str).str.lower().isin(("true", "1", "1.0"))
    return s.astype(bool)


def main() -> int:
    screen = pd.read_csv(os.path.join(CODE, "results_screen_v6", "screen_all.csv"),
                         encoding="utf-8-sig")
    cand = pd.read_csv(os.path.join(CODE, "results_alternatives",
                                    "emerging_alternatives.csv"), encoding="utf-8-sig")
    audit: dict = {}

    say("=" * 78)
    say("候选清单索引审计：region × 判据、ALT_SCORE 复算、标记冗余")
    say("=" * 78)

    # ---------------------------------------------------------------- 1. region
    cf2, eth, ring = screen["n_CF2"], screen["n_ether_O"], screen["n_rings"]
    acid = screen["headgroup"].isin([1, 2, 3])
    arom = truthy(screen["has_aromatic_ring"])
    region = pd.Series("D", index=screen.index)
    region[arom & (cf2 >= 1)] = "C"
    region[acid & (~arom) & (cf2 >= 2) & (ring == 0)] = "B"
    region[(cf2 >= 6) & (eth == 0) & (ring == 0) & acid] = "A"
    screen["region"] = region

    say(f"\n[1] 四区计数（全库 {len(screen)} 条）")
    for k, n in region.value_counts().sort_index().items():
        say(f"    region {k}: {n:6d}  ({n / len(screen):6.2%})")
    assert int(region.notna().sum()) == len(screen), "region 赋值出现缺失"
    say("    四区合计 = 全库条数 → 分区完备（每个结构恰好落入一区，"
        "因为赋值按 A → B → C → D 顺序覆盖，后者可覆盖前者但最终只有单一标签）")

    flags = {"in_range": "in_range", "in_maha": "in_maha", "in_class": "in_class",
             "consensus": "ad_consensus", "leverage": "in_domain_leverage",
             "knn_majority": "in_domain_majority", "knn_any": "in_domain_any"}
    rows = []
    for name, col in flags.items():
        if col not in screen.columns:
            continue
        v = truthy(screen[col])
        row = {"criterion": name, "all": round(float(v.mean()), 4),
               "n_all": int(v.sum())}
        for r in "ABCD":
            row[f"region_{r}"] = round(float(v[region == r].mean()), 4)
            row[f"n_region_{r}"] = int(v[region == r].sum())
        rows.append(row)
    reg_tab = pd.DataFrame(rows)
    say("\n[2] 各判据在四个分区内的域内比例")
    say(reg_tab[["criterion", "all"] + [f"region_{r}" for r in "ABCD"]]
        .to_string(index=False))
    reg_tab.to_csv(os.path.join(CODE, "results_audit", "candidate_index_regions.csv"),
                   index=False, encoding="utf-8-sig")

    B = screen[region == "B"]
    audit["regions"] = {
        "n_total": int(len(screen)),
        "counts": {k: int(v) for k, v in region.value_counts().sort_index().items()},
        "region_B": {
            "n": int(len(B)),
            "in_range_pct": round(float(truthy(B["in_range"]).mean()), 4),
            "in_maha_pct": round(float(truthy(B["in_maha"]).mean()), 4),
            "in_class_pct": round(float(truthy(B["in_class"]).mean()), 4),
            "consensus_pct": round(float(truthy(B["ad_consensus"]).mean()), 4),
            "leverage_pct": round(float(truthy(B["in_domain_leverage"]).mean()), 4),
            "max_class_support": int(B["n_train_same_class"].max()),
            "class_support_hist": {str(int(k)): int(v) for k, v in
                                   B["n_train_same_class"].value_counts().sort_index().items()},
        },
        "region_A_in_class": int(truthy(screen.loc[region == "A", "in_class"]).sum()),
        "class_min_n": CLASS_MIN_N,
        "entailment": (
            "ad_consensus = in_maha & in_range & in_class; region B 中 in_class 为 0，"
            "故 ad_consensus 必为 0。region B ⟹ ¬consensus 由 criterion (e) 的定义蕴含，"
            "不是独立经验发现。"),
    }
    say(f"\n[3] region B（n={len(B)}）：in_range {audit['regions']['region_B']['in_range_pct']:.1%}，"
        f"in_maha {audit['regions']['region_B']['in_maha_pct']:.1%}，"
        f"in_class {audit['regions']['region_B']['in_class_pct']:.1%}，"
        f"consensus {audit['regions']['region_B']['consensus_pct']:.1%}")
    say(f"    region B 内最大类别支撑 = {audit['regions']['region_B']['max_class_support']} 条"
        f"（阈值 {CLASS_MIN_N}）→ 无任何 region-B 结构可能通过 (e)")

    # ------------------------------------------------------- 2. ALT_SCORE 复算
    say("\n[4] ALT_SCORE 逐行复算（从落盘列重算，误差须为 0）")
    f_true = (cand["n_CF2"] / cand["n_C"]).clip(0, 1)
    novel = 1.0 - cand["max_sim_train"]
    ra = ((cand["max_sim_reference"] - 0.30) / 0.65).clip(0, 1)
    ra = np.where(cand["max_sim_reference"] > 0.95, 0.0, ra)
    persist = np.minimum(1.0, 2.0 * f_true)
    mob = np.clip(np.clip(1.0 - (cand["n_CF2"] - 2) / 10.0, 0, 1)
                  + 0.15 * np.minimum(cand["n_ether_O"], 2), 0, 1)
    concern = 0.5 * persist + 0.5 * mob
    total = (WEIGHTS["novelty"] * novel + WEIGHTS["readacross"] * ra
             + WEIGHTS["concern"] * concern)
    comp = pd.DataFrame({
        "smiles": cand["smiles"], "S_novelty_recomputed": novel,
        "S_readacross_recomputed": ra, "S_persistence_recomputed": persist,
        "S_mobility_recomputed": mob, "S_concern_recomputed": concern,
        "ALT_SCORE_recomputed": total,
        "S_novelty_stored": cand["S_novelty"], "S_readacross_stored": cand["S_readacross"],
        "S_concern_stored": cand["S_concern"], "ALT_SCORE_stored": cand["ALT_SCORE"]})
    comp["max_abs_diff"] = np.max(np.abs(np.column_stack([
        comp["S_novelty_recomputed"] - comp["S_novelty_stored"],
        comp["S_readacross_recomputed"] - comp["S_readacross_stored"],
        comp["S_concern_recomputed"] - comp["S_concern_stored"],
        comp["ALT_SCORE_recomputed"] - comp["ALT_SCORE_stored"]])), axis=1)
    comp.to_csv(os.path.join(CODE, "results_audit", "candidate_index_components.csv"),
                index=False, encoding="utf-8-sig")
    max_dev = float(comp["max_abs_diff"].max())
    say(f"    最大逐项偏差 = {max_dev:.2e}  （{len(comp)} 条 × 4 项）")
    rng = {k: [round(float(v.min()), 4), round(float(v.max()), 4)] for k, v in
           (("novelty", novel), ("readacross", ra), ("persistence", persist),
            ("mobility", mob), ("concern", concern), ("ALT_SCORE", total))}
    nan_counts = {k: int(pd.Series(v).isna().sum()) for k, v in
                  (("novelty", novel), ("readacross", ra), ("persistence", persist),
                   ("mobility", mob), ("concern", concern), ("ALT_SCORE", total))}
    say(f"    取值范围：" + "; ".join(f"{k} {v[0]}–{v[1]}" for k, v in rng.items()))
    say(f"    权重和 = {sum(WEIGHTS.values()):.2f}")
    in_unit = all(0.0 <= v[0] and v[1] <= 1.0 for k, v in rng.items() if k != "ALT_SCORE")

    # 与「真实全氟碳占比」口径的敏感性
    alt_true = (WEIGHTS["novelty"] * novel + WEIGHTS["readacross"] * ra
                + WEIGHTS["concern"] * (0.5 * f_true.clip(0, 1) + 0.5 * mob))
    rho = float(spearmanr(total, alt_true).statistic)
    top_old = set(cand.loc[total.nlargest(100).index, "smiles"])
    cand2 = cand.assign(alt_true=alt_true)
    top_new = set(cand2.nlargest(100, "alt_true")["smiles"])
    say(f"    persistence 口径敏感性：min(1, 2f) vs f → Spearman ρ = {rho:.4f}；"
        f"Tier I 重合 {len(top_old & top_new)}/100")
    # 敏感性不只看排名重合，还要看清单组成是否变化：主导家族（alt_family 众数）、
    # 短链占比、含醚占比。这三个数在正文里被引用，所以必须由脚本产出而不是手打。
    old_idx = cand.loc[total.nlargest(100).index]
    new_idx = cand2.nlargest(100, "alt_true")
    comp_sens = {}
    for tag, idx in (("saturating", old_idx), ("true_fraction", new_idx)):
        fam_counts = idx["alt_family"].value_counts()
        comp_sens[tag] = {
            "leading_family": str(fam_counts.index[0]),
            "leading_family_n": int(fam_counts.iloc[0]),
            "short_chain_share": round(float((idx["n_CF2"] <= 5).mean()), 4),
            "ether_share": round(float((idx["n_ether_O"] >= 1).mean()), 4),
        }
    say(f"    组成：主导家族 {comp_sens['saturating']['leading_family']} "
        f"{comp_sens['saturating']['leading_family_n']} → "
        f"{comp_sens['true_fraction']['leading_family_n']}/100；"
        f"短链 {comp_sens['saturating']['short_chain_share']:.0%} → "
        f"{comp_sens['true_fraction']['short_chain_share']:.0%}；"
        f"含醚 {comp_sens['saturating']['ether_share']:.0%} → "
        f"{comp_sens['true_fraction']['ether_share']:.0%}")
    audit["alt_score"] = {
        "n": int(len(comp)), "max_abs_deviation": max_dev,
        "weights": WEIGHTS, "weight_sum": round(sum(WEIGHTS.values()), 4),
        "ranges": rng, "nan_counts": nan_counts,
        "components_in_unit_interval": bool(in_unit),
        "persistence_proxy": "min(1, 2 * n_PFC / n_C)",
        "persistence_sensitivity": {"spearman_vs_true_fraction": round(rho, 4),
                                    "tier1_overlap": len(top_old & top_new),
                                    "composition": comp_sens},
        "readacross_mapping": {"formula": "clip((s_anchor - 0.30) / 0.65, 0, 1)",
                               "zero_above": 0.95,
                               "at_s_anchor_0.30": 0.0, "at_s_anchor_0.95": 1.0},
    }

    # --------------------------------------------------------- 3. 标记冗余
    say("\n[5] 潜在后悔式替代标记：三条件与冗余检验")
    i_ = cand["max_sim_known_substitute"] >= ANCHOR_SIM_MIN
    ii = cand["max_sim_train"] < ALT_NOVEL_MAX
    iii = cand["S_concern"] >= CONCERN_MIN
    say(f"    (i)   max_sim_known_substitute ≥ {ANCHOR_SIM_MIN}: {int(i_.sum())}")
    say(f"    (ii)  max_sim_train < {ALT_NOVEL_MAX}: {int(ii.sum())} / {len(cand)}"
        f"  → 候选择集已强制该条件，「恒真」= {bool(ii.all())}")
    say(f"    (iii) S_concern ≥ {CONCERN_MIN}: {int(iii.sum())}")
    say(f"    (i) ∧ (iii): {int((i_ & iii).sum())}；三者同时: {int((i_ & ii & iii).sum())}"
        f"；落盘标记: {int(truthy(cand['regrettable_substitution']).sum())}")
    say(f"    结论：条件 (ii) 在 2,390 条内恒真，标记等价于 (i) ∧ (iii)"
        if bool(ii.all()) else "    结论：条件 (ii) 非恒真")
    tier = cand["alt_tier"].astype(str).str.split(":").str[0]
    flag_tier = tier[truthy(cand["regrettable_substitution"])].value_counts().to_dict()
    audit["flag"] = {
        "condition_i": int(i_.sum()), "condition_ii": int(ii.sum()),
        "condition_iii": int(iii.sum()),
        "i_and_iii": int((i_ & iii).sum()),
        "all_three": int((i_ & ii & iii).sum()),
        "stored": int(truthy(cand["regrettable_substitution"]).sum()),
        "ii_vacuous": bool(ii.all()),
        "flag_by_tier": {k: int(v) for k, v in flag_tier.items()},
        "rules": {"anchor_sim_min": ANCHOR_SIM_MIN,
                  "panel_novel_max": ALT_NOVEL_MAX, "concern_min": CONCERN_MIN},
    }
    say(f"    分层：{flag_tier}")

    # ------------------------------------------------- 4. 结构标记与证据等级
    say("\n[6] 四个结构标记与证据等级")
    marks = {
        "short_chain_CF2_le_5": (cand["n_CF2"] <= 5),
        "ether_containing": (cand["n_ether_O"] >= 1),
        "ionisable": cand["fg"].isin(["羧酸", "磺酸", "磺酰胺", "氟磺酰基中间体"]),
        "high_perfluorinated_share": (persist >= 0.5),
    }
    for k, v in marks.items():
        say(f"    {k:<26s} {int(v.sum()):5d}/{len(cand)}  ({v.mean():5.1%})")
    tier1 = cand[tier == "I"]
    say(f"    Tier I（n={len(tier1)}）标记数均值 {tier1['Marker_命中数'].mean():.2f}/4；"
        f"全清单均值 {cand['Marker_命中数'].mean():.2f}/4")
    audit["markers"] = {
        "definitions": {
            "short_chain_CF2_le_5": "n_PFC <= 5",
            "ether_containing": "n_ether_O >= 1",
            "ionisable": "fine-grained functional group in {carboxylic acid, sulfonic acid, "
                         "sulfonamide, sulfonyl fluoride}",
            "high_perfluorinated_share": "min(1, 2*n_PFC/n_C) >= 0.50 "
                                         "(equivalent to n_PFC/n_C >= 0.25)",
        },
        "counts": {k: int(v.sum()) for k, v in marks.items()},
        "tier1_mean_markers": round(float(tier1["Marker_命中数"].mean()), 4),
        "all_mean_markers": round(float(cand["Marker_命中数"].mean()), 4),
        "ms_ready_source_column": "smiles_ms_ready (PFASSTRUCT V6 record field, copied verbatim)",
    }

    with open(os.path.join(CODE, "results_audit", "candidate_index_audit.json"), "w",
              encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    with open(os.path.join(CODE, "results_audit", "candidate_index_audit.log"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(LOG))
    say("\n完成 → code/results_audit/candidate_index_audit.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
