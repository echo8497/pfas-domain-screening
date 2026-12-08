#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""build_s13_selection_audit.py — 生成 Table S13（Additional file 14）
================================================================================

把两套审计产物合并成一张机器可读的补充表，回答四条审稿意见：

  block `model_selection`    每终点：外折选族 vs 嵌套选族 vs 三个固定族
  block `random_replicates`  每终点 × 5 个随机种子（若已跑）
  block `region_by_criterion` 四区 × 五判据的域内比例（region B 与 (e) 是否等价）
  block `alt_score_check`    ALT_SCORE 逐项复算与口径敏感性
  block `flag_redundancy`    238 标志的三条件与冗余判定

用法
----
    python code/tools/build_s13_selection_audit.py
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
AUD = os.path.join(CODE, "results_audit")
OUT = os.path.join(ROOT, "supplementary_tables", "Table_S13_model_selection_and_index_audit.csv")

ROW_COLS = ["block", "endpoint", "item", "value", "unit", "note"]


def rows_model_selection() -> list[dict]:
    p = os.path.join(AUD, "model_selection_audit.csv")
    if not os.path.exists(p):
        return []
    d = pd.read_csv(p, encoding="utf-8-sig")
    out = []
    for _, r in d.iterrows():
        out.append({"block": "model_selection", "endpoint": r["endpoint"],
                    "item": "n_labeled / n_pos / n_clusters",
                    "value": f"{int(r['n_labeled'])} / {int(r['n_pos'])} / {int(r['n_clusters'])}",
                    "unit": "substances", "note": ""})
        out.append({"block": "model_selection", "endpoint": r["endpoint"],
                    "item": "family retained on outer-fold AUROC",
                    "value": r["selected_family"], "unit": "",
                    "note": "the pipeline convention reported in Table 1"})
        out.append({"block": "model_selection", "endpoint": r["endpoint"],
                    "item": "AUROC (outer-fold selection)",
                    "value": round(float(r["AUROC"]), 4), "unit": "",
                    "note": "mean of per-fold values"})
        out.append({"block": "model_selection", "endpoint": r["endpoint"],
                    "item": "AUROC (nested selection)",
                    "value": round(float(r["nested_AUROC"]), 4), "unit": "",
                    "note": "family re-selected inside every outer training set"})
        out.append({"block": "model_selection", "endpoint": r["endpoint"],
                    "item": "selection bias in AUROC",
                    "value": round(float(r["delta_AUROC_selection_bias"]), 4), "unit": "",
                    "note": "outer-fold minus nested"})
        for fam in ("LR", "RF", "SVM"):
            col = f"AUROC__{fam}"
            if col in d.columns:
                out.append({"block": "model_selection", "endpoint": r["endpoint"],
                            "item": f"AUROC (fixed {fam})",
                            "value": round(float(r[col]), 4), "unit": "",
                            "note": "no selection; sensitivity analysis"})
        out.append({"block": "model_selection", "endpoint": r["endpoint"],
                    "item": "AUPRC (outer / nested)",
                    "value": f"{r['AUPRC']:.4f} / {r['nested_AUPRC']:.4f}", "unit": "",
                    "note": "AUPRC is the primary measure and is never a maximum over families"})
        out.append({"block": "model_selection", "endpoint": r["endpoint"],
                    "item": "MCC (outer / nested)",
                    "value": f"{r['MCC']:.4f} / {r['nested_MCC']:.4f}", "unit": "",
                    "note": "MCC at a fixed 0.5 threshold"})
        out.append({"block": "model_selection", "endpoint": r["endpoint"],
                    "item": "families chosen across nested folds",
                    "value": r["nested_picks"], "unit": "folds", "note": ""})
    return out


def rows_random() -> list[dict]:
    p = os.path.join(AUD, "random_replicate_audit.csv")
    if not os.path.exists(p):
        return []
    d = pd.read_csv(p, encoding="utf-8-sig")
    out = []
    for _, r in d.iterrows():
        out.append({"block": "random_replicates", "endpoint": r["endpoint"],
                    "item": f"AUROC, random split seed {int(r['seed'])}",
                    "value": round(float(r["AUROC_random"]), 4), "unit": "",
                    "note": f"family retained: {r['selected_family']}"})
    return out


def rows_regions() -> list[dict]:
    p = os.path.join(AUD, "candidate_index_regions.csv")
    if not os.path.exists(p):
        return []
    d = pd.read_csv(p, encoding="utf-8-sig")
    out = []
    for _, r in d.iterrows():
        for reg in "ABCD":
            out.append({"block": "region_by_criterion", "endpoint": "all 19,767",
                        "item": f"{r['criterion']} inside — region {reg}",
                        "value": round(float(r[f"region_{reg}"]), 4), "unit": "share",
                        "note": f"{int(r[f'n_region_{reg}'])} structures"})
        out.append({"block": "region_by_criterion", "endpoint": "all 19,767",
                    "item": f"{r['criterion']} inside — all regions",
                    "value": round(float(r["all"]), 4), "unit": "share",
                    "note": f"{int(r['n_all'])} structures"})
    return out


def _family_en(name: str) -> str:
    """把中文族名翻成英文族名。

    未登记的取值一律中止（不能像 `.fillna(raw)` 那样原样透传），并断言结果不含 CJK，
    否则中文会漏进英文补充表。
    """
    import make_supplementary_tables as MST
    if name not in MST.FAMILY_MAP:
        raise SystemExit(f"unregistered alternative family in the released table: {name!r}")
    en = MST.FAMILY_MAP[name]
    if any("\u4e00" <= ch <= "\u9fff" for ch in en):
        raise SystemExit(f"CJK leaked into an English table cell: {en!r}")
    return en


def rows_index() -> list[dict]:
    p = os.path.join(AUD, "candidate_index_audit.json")
    if not os.path.exists(p):
        return []
    a = json.loads(open(p, encoding="utf-8").read())
    out = []
    rb = a["regions"]["region_B"]
    out += [
        {"block": "region_by_criterion", "endpoint": "region B",
         "item": "maximum class support in region B", "value": rb["max_class_support"],
         "unit": "panel substances",
         "note": f"criterion (e) requires >= {a['regions']['class_min_n']}; no region-B "
                 f"structure can therefore pass (e), and consensus = range & maha & class "
                 f"is 0/2,468 by construction"},
        {"block": "region_by_criterion", "endpoint": "region A",
         "item": "structures inside the class-coverage criterion",
         "value": a["regions"]["region_A_in_class"], "unit": "structures",
         "note": "region A is likewise excluded from the consensus domain by construction"},
    ]
    s = a["alt_score"]
    out += [
        {"block": "alt_score_check", "endpoint": "all 2,389", "item": "candidates recomputed",
         "value": s["n"], "unit": "structures", "note": ""},
        {"block": "alt_score_check", "endpoint": "all 2,389",
         "item": "maximum absolute deviation from released ALT_SCORE",
         "value": f"{s['max_abs_deviation']:.2e}", "unit": "score units",
         "note": "components recomputed from n_PFC, n_C, n_ether_O, s_panel, s_anchor"},
        {"block": "alt_score_check", "endpoint": "all 2,389", "item": "weight sum",
         "value": s["weight_sum"], "unit": "", "note": "0.35 + 0.20 + 0.45"},
        {"block": "alt_score_check", "endpoint": "all 2,389", "item": "components in [0,1]",
         "value": s["components_in_unit_interval"], "unit": "bool", "note": ""},
        {"block": "alt_score_check", "endpoint": "all 2,389",
         "item": "persistence-proxy sensitivity (Spearman vs unsaturating fraction)",
         "value": s["persistence_sensitivity"]["spearman_vs_true_fraction"], "unit": "rho",
         "note": "ranking is highly correlated but tier membership is not; see Section 4.2"},
        {"block": "alt_score_check", "endpoint": "top 100",
         "item": "Tier I overlap under the two persistence definitions",
         "value": s["persistence_sensitivity"]["tier1_overlap"], "unit": "of 100", "note": ""},
    ]
    comp = s["persistence_sensitivity"]["composition"]
    for tag, definition in (("saturating", "min(1, 2 n_PFC/n_C)"),
                            ("true_fraction", "n_PFC/n_C")):
        c = comp[tag]
        out.append({"block": "alt_score_check", "endpoint": "top 100",
                    "item": f"leading family under persistence = {definition}",
                    "value": c["leading_family_n"], "unit": "of 100",
                    "note": _family_en(c["leading_family"])})
        out.append({"block": "alt_score_check", "endpoint": "top 100",
                    "item": f"short-chain share under persistence = {definition}",
                    "value": round(float(c["short_chain_share"]), 4), "unit": "share", "note": ""})
        out.append({"block": "alt_score_check", "endpoint": "top 100",
                    "item": f"ether-containing share under persistence = {definition}",
                    "value": round(float(c["ether_share"]), 4), "unit": "share", "note": ""})
    for k, v in s["ranges"].items():
        out.append({"block": "alt_score_check", "endpoint": "all 2,389",
                    "item": f"range of {k}", "value": f"{v[0]} to {v[1]}", "unit": "",
                    "note": f"missing values: {s['nan_counts'][k]}"})
    f = a["flag"]
    out += [
        {"block": "flag_redundancy", "endpoint": "all 2,389",
         "item": "condition (i) anchor similarity >= 0.45", "value": f["condition_i"],
         "unit": "candidates", "note": ""},
        {"block": "flag_redundancy", "endpoint": "all 2,389",
         "item": "condition (ii) panel similarity < 0.60", "value": f["condition_ii"],
         "unit": "candidates",
         "note": "satisfied by construction: the same <0.60 cutoff is part of the candidate "
                 "selection filter, so the condition cannot exclude anything within the list"},
        {"block": "flag_redundancy", "endpoint": "all 2,389",
         "item": "condition (iii) structural concern >= 0.60", "value": f["condition_iii"],
         "unit": "candidates", "note": ""},
        {"block": "flag_redundancy", "endpoint": "all 2,389",
         "item": "(i) and (iii)", "value": f["i_and_iii"], "unit": "candidates",
         "note": "equals the flagged set, confirming that (ii) is vacuous"},
        {"block": "flag_redundancy", "endpoint": "all 2,389",
         "item": "flagged candidates released", "value": f["stored"],
         "unit": "candidates",
         "note": "; ".join(f"Tier {k}: {f['flag_by_tier'][k]}"
                           for k in ("I", "II", "III") if k in f["flag_by_tier"])},
    ]
    return out


def main() -> int:
    rows = rows_model_selection() + rows_random() + rows_regions() + rows_index()
    if not rows:
        print("nothing to write: run the audit scripts first")
        return 1
    df = pd.DataFrame(rows)[ROW_COLS]
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    blocks = df["block"].value_counts().to_dict()
    print(f"wrote {OUT}")
    print(f"  rows {len(df)}; blocks {blocks}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
