#!/usr/bin/env python3
"""Regenerate the final homodimer input table through the cross-dimer path."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/home/rb1820/BLA-ML")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUNSCRIPTS = ROOT / "RunScripts_plus_CPBP"
if str(RUNSCRIPTS) not in sys.path:
    sys.path.insert(0, str(RUNSCRIPTS))

from cross_dimer_descriptor_pipeline import fragment_composition_notes, mismatch_descriptors, monomer_descriptors
from predict_final_properties_from_xyz import descriptor_row


SOURCE_INPUT = (
    ROOT
    / "Curated_OpenShellGap_Definition_Inputs_plus_CPBP"
    / "ALL_SYSTEMS_curated_inputs_contactlocal_bla_3p4_counts_3p4_3p6_4p0_plus_CPBP_spin_min_frontier_gap.csv"
)
OUT_DIR = ROOT / "CrossDimer_Homodimer_FullValidation" / "CrossPath_Input"
OUT_INPUT = OUT_DIR / "ALL_SYSTEMS_crosspath_homodimer_inputs_spin_min_frontier_gap.csv"

SYSTEM_MONOMERS = {
    "phenalenyl": ROOT / "phenalenyl" / "Monomer",
    "olympicenyl": ROOT / "olympicenyl" / "Monomer",
    "fluorenyl": ROOT / "fluorenyl" / "Monomer",
    "CPBP": ROOT / "CPBP" / "Monomer",
}

COMPACT_FEATURES = [
    "bla_fragment_mean",
    "contact_region_bla_mean",
    "contact_min_cc_distance",
    "stack_interplane_distance",
    "stack_lateral_slip",
    "stack_plane_normal_angle_deg",
    "contact_interfragment_distance_std",
    "projected_pi_overlap_area",
    "projected_pi_overlap_fraction_min",
    "pi_projected_area_mean",
    "n_interfragment_c_contacts_3p4",
    "n_interfragment_c_contacts_3p6",
    "n_interfragment_c_contacts_4p0",
    "mean_top10_closest_c_distances",
    "contact_density_3p6_per_overlap_area",
]


def as_float(value):
    try:
        return float(value)
    except Exception:
        return math.nan


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(SOURCE_INPUT)
    monomer_cache = {}
    rows = []
    failures = []

    for i, row in source.iterrows():
        system = row["system"]
        xyz = Path(row["xyz_file"])
        try:
            dimer = descriptor_row(xyz).iloc[0].to_dict()
            monomer_dir = SYSTEM_MONOMERS[system]
            if system not in monomer_cache:
                mon_a = monomer_descriptors(monomer_dir, "monomer_a")
                mon_b = monomer_descriptors(monomer_dir, "monomer_b")
                mismatch = mismatch_descriptors(mon_a, mon_b)
                monomer_cache[system] = (mon_a, mon_b, mismatch)
            mon_a, mon_b, mismatch = monomer_cache[system]
            assignment = fragment_composition_notes(xyz, mon_a, mon_b)

            out = {
                "id": row["id"],
                "system": system,
                "orca_index": row["orca_index"],
                "xyz_file": row["xyz_file"],
            }
            for feature in COMPACT_FEATURES:
                out[feature] = dimer.get(feature, math.nan)
            out["has_intermonomer_cc_sigma_bond"] = dimer.get("has_intermonomer_cc_sigma_bond", math.nan)
            out["intermonomer_detection"] = dimer.get("intermonomer_detection")

            for col in source.columns:
                if col.startswith("target_") or col in {"alpha_homo_ev", "alpha_lumo_ev", "beta_homo_ev", "beta_lumo_ev"}:
                    out[col] = row[col]

            for key, value in mon_a.items():
                if key.endswith("_dir") or key.endswith("_out") or key.endswith("_xyz") or key.endswith("_composition"):
                    continue
                out[key] = value
            for key, value in mon_b.items():
                if key.endswith("_dir") or key.endswith("_out") or key.endswith("_xyz") or key.endswith("_composition"):
                    continue
                out[key] = value
            out.update(mismatch)
            out.update(assignment)
            rows.append(out)
        except Exception as exc:
            failures.append({"id": row.get("id"), "xyz_file": row.get("xyz_file"), "error": repr(exc)})

        if (i + 1) % 250 == 0:
            print(f"processed {i + 1}/{len(source)}")

    regenerated = pd.DataFrame(rows)
    regenerated.to_csv(OUT_INPUT, index=False)

    comparison_rows = []
    merged = source[["id"] + COMPACT_FEATURES].merge(
        regenerated[["id"] + COMPACT_FEATURES],
        on="id",
        suffixes=("_source", "_crosspath"),
        how="outer",
    )
    for feature in COMPACT_FEATURES:
        a = pd.to_numeric(merged[f"{feature}_source"], errors="coerce")
        b = pd.to_numeric(merged[f"{feature}_crosspath"], errors="coerce")
        diff = (a - b).abs()
        comparison_rows.append(
            {
                "feature": feature,
                "max_abs_diff": float(diff.max(skipna=True)),
                "mean_abs_diff": float(diff.mean(skipna=True)),
                "n_diff_gt_1e_9": int((diff > 1e-9).sum()),
                "n_diff_gt_1e_6": int((diff > 1e-6).sum()),
            }
        )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(OUT_DIR / "crosspath_vs_final_descriptor_comparison.csv", index=False)

    mismatch_cols = [
        "is_cross_dimer",
        "monomer_somo_mismatch_ev",
        "monomer_spin_min_gap_mismatch_ev",
        "monomer_atom_count_mismatch",
        "monomer_carbon_count_mismatch",
    ]
    mismatch_summary = regenerated[mismatch_cols].describe(include="all").to_dict()
    manifest = {
        "source_input": str(SOURCE_INPUT),
        "crosspath_input": str(OUT_INPUT),
        "n_source_rows": int(len(source)),
        "n_crosspath_rows": int(len(regenerated)),
        "systems": {str(k): int(v) for k, v in regenerated["system"].value_counts().sort_index().items()},
        "failures": failures,
        "descriptor_comparison_csv": str(OUT_DIR / "crosspath_vs_final_descriptor_comparison.csv"),
        "mismatch_summary": mismatch_summary,
    }
    (OUT_DIR / "crosspath_input_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
