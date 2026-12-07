#!/usr/bin/env python3
"""Predict final BLA-ML properties from a dimer XYZ file.

This script uses the final SpinMinGap plus-CPBP Extra Trees model and the final
compact descriptor policy:
  - contact-local BLA cutoff: 3.4 A
  - C...C contact counts: 3.4, 3.6, 4.0 A
  - no inverse-r6 descriptor in the final selected feature set
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/home/rb1820/BLA-ML")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bla_gap_ml as core


DEFAULT_MODEL = (
    ROOT
    / "Curated_SpinMinGap_plus_CPBP_CompactNoR6_3p4LocalBLA_ExtraTrees"
    / "models"
    / "best_clean_models.pkl"
)

MAIN_TARGETS = [
    "target_somo_stabilization_mev",
    "target_interaction_energy_kcal_mol",
    "target_frontier_gap_ev",
    "target_somo_somo_coupling_proxy_mev",
    "target_alpha_beta_somo_splitting_mev",
]

TARGET_LABELS = {
    "target_somo_stabilization_mev": "SOMO stabilization (meV)",
    "target_interaction_energy_kcal_mol": "Interaction energy (kcal/mol)",
    "target_frontier_gap_ev": "Spin-min frontier gap (eV)",
    "target_somo_somo_coupling_proxy_mev": "SOMO splitting / 2 (meV)",
    "target_alpha_beta_somo_splitting_mev": "Alpha/beta SOMO splitting (meV)",
}


def fragment_node_sets(labels: dict[int, int]) -> list[set[int]]:
    fragments = sorted(
        set(labels.values()),
        key=lambda label: sum(1 for value in labels.values() if value == label),
        reverse=True,
    )
    return [{idx for idx, label in labels.items() if label == frag} for frag in fragments[:2]]


def contact_augmented_descriptors(atomic_numbers: list[int], coords: np.ndarray) -> dict[str, float]:
    bonds = core.build_bonds(atomic_numbers, coords)
    pi_nodes, _ = core.choose_pi_atom_indices(atomic_numbers, coords, bonds, None)
    carbon_nodes, cc_edges, _ = core.carbon_graph(atomic_numbers, bonds, allowed_nodes=pi_nodes)
    labels = core.fragment_labels(carbon_nodes, cc_edges)
    fragments = fragment_node_sets(labels)
    out = {
        "contact_region_bla_mean": math.nan,
        "contact_region_bla_bond_fraction": math.nan,
        "contact_region_cc_bond_count": 0.0,
        "n_interfragment_c_contacts_3p4": 0.0,
        "n_interfragment_c_contacts_3p6": 0.0,
        "n_interfragment_c_contacts_4p0": 0.0,
        "mean_top10_closest_c_distances": math.nan,
        "contact_density_3p6_per_overlap_area": math.nan,
    }
    if len(fragments) < 2:
        return out

    frag_a, frag_b = fragments[0], fragments[1]
    carbon_a = [idx for idx in frag_a if atomic_numbers[idx] == 6]
    carbon_b = [idx for idx in frag_b if atomic_numbers[idx] == 6]
    pair_distances = [core.norm(coords[i] - coords[j]) for i in carbon_a for j in carbon_b]
    if not pair_distances:
        return out

    sorted_distances = sorted(pair_distances)
    out.update(
        {
            "n_interfragment_c_contacts_3p4": float(sum(d <= 3.4 for d in pair_distances)),
            "n_interfragment_c_contacts_3p6": float(sum(d <= 3.6 for d in pair_distances)),
            "n_interfragment_c_contacts_4p0": float(sum(d <= 4.0 for d in pair_distances)),
            "mean_top10_closest_c_distances": float(np.mean(sorted_distances[: min(10, len(sorted_distances))])),
        }
    )

    close_pi_atoms = set()
    contact_local_bla_cutoff = 3.4
    for i in carbon_a:
        if any(core.norm(coords[i] - coords[j]) <= contact_local_bla_cutoff for j in carbon_b):
            close_pi_atoms.add(i)
    for j in carbon_b:
        if any(core.norm(coords[i] - coords[j]) <= contact_local_bla_cutoff for i in carbon_a):
            close_pi_atoms.add(j)

    contact_edges = [(i, j, d) for i, j, d in cc_edges if i in close_pi_atoms or j in close_pi_atoms]
    if len(contact_edges) >= 4:
        lengths = [d for _, _, d in contact_edges]
        med = statistics.median(lengths)
        short = [d for d in lengths if d <= med]
        long = [d for d in lengths if d > med]
        if short and long:
            out["contact_region_bla_mean"] = float(np.mean(long) - np.mean(short))
            out["contact_region_bla_bond_fraction"] = float(len(contact_edges) / len(cc_edges)) if cc_edges else math.nan
            out["contact_region_cc_bond_count"] = float(len(contact_edges))
    return out


def descriptor_row(xyz_path: Path) -> pd.DataFrame:
    atomic_numbers, coords = core.read_xyz(xyz_path)
    raw = core.descriptor_from_atoms(
        atomic_numbers,
        coords,
        {"id": xyz_path.stem, "xyz_file": str(xyz_path)},
    )
    if float(raw.get("has_intermonomer_cc_sigma_bond", 0) or 0) >= 0.5:
        raise ValueError("Intermonomer C-C sigma bond detected; this is outside the noncovalent dimer model domain.")

    frag1 = raw.get("frag1_bla_long_minus_short")
    frag2 = raw.get("frag2_bla_long_minus_short")
    if frag1 is None or frag2 is None:
        raise ValueError("Could not compute two fragment BLA values. Check that the XYZ is a two-fragment pi dimer.")

    contact = contact_augmented_descriptors(atomic_numbers, coords)
    overlap_area = raw.get("projected_pi_overlap_area")
    if overlap_area and float(overlap_area) > 1e-8:
        contact["contact_density_3p6_per_overlap_area"] = contact["n_interfragment_c_contacts_3p6"] / float(overlap_area)

    clean = {
        "id": xyz_path.stem,
        "xyz_file": str(xyz_path),
        "bla_fragment_mean": 0.5 * (float(frag1) + float(frag2)),
        "contact_region_bla_mean": contact["contact_region_bla_mean"],
        "contact_min_cc_distance": raw.get("min_intermonomer_cc_distance"),
        "stack_interplane_distance": raw.get("interplane_distance"),
        "stack_lateral_slip": raw.get("lateral_slip"),
        "stack_plane_normal_angle_deg": raw.get("plane_normal_angle_deg"),
        "contact_interfragment_distance_std": raw.get("interfragment_carbon_distance_std"),
        "projected_pi_overlap_area": raw.get("projected_pi_overlap_area"),
        "projected_pi_overlap_fraction_min": raw.get("projected_pi_overlap_fraction_min"),
        "pi_projected_area_mean": raw.get("pi_projected_area_mean"),
        "n_interfragment_c_contacts_3p4": contact["n_interfragment_c_contacts_3p4"],
        "n_interfragment_c_contacts_3p6": contact["n_interfragment_c_contacts_3p6"],
        "n_interfragment_c_contacts_4p0": contact["n_interfragment_c_contacts_4p0"],
        "mean_top10_closest_c_distances": contact["mean_top10_closest_c_distances"],
        "contact_density_3p6_per_overlap_area": contact["contact_density_3p6_per_overlap_area"],
        "has_intermonomer_cc_sigma_bond": raw.get("has_intermonomer_cc_sigma_bond"),
        "intermonomer_detection": raw.get("intermonomer_halves_assumed"),
    }
    return pd.DataFrame([clean])


def predict_from_row(row: pd.DataFrame, model_path: Path, targets: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    with model_path.open("rb") as handle:
        bundle = pickle.load(handle)

    prediction_rows = []
    for target in targets:
        if target not in bundle["models"]:
            continue
        item = bundle["models"][target]
        model = item["model"]
        features = item["features"]
        missing = [feature for feature in features if feature not in row.columns]
        if missing:
            raise ValueError(f"Missing required descriptors for {target}: {missing}")
        pred = float(model.predict(row[features])[0])
        prediction_rows.append(
            {
                "target": target,
                "property": TARGET_LABELS.get(target, target),
                "prediction": pred,
                "feature_group": item.get("feature_group"),
                "model": item.get("model_name"),
            }
        )
    return row, pd.DataFrame(prediction_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xyz", help="Path to a dimer XYZ file.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to best_clean_models.pkl.")
    parser.add_argument("--output-prefix", default=None, help="Optional output prefix for descriptor/prediction CSV files.")
    parser.add_argument("--all-targets", action="store_true", help="Predict every target in the model bundle.")
    parser.add_argument("--json", action="store_true", help="Print JSON output instead of tables.")
    args = parser.parse_args()

    xyz_path = Path(args.xyz).resolve()
    model_path = Path(args.model).resolve()
    row = descriptor_row(xyz_path)

    with model_path.open("rb") as handle:
        bundle = pickle.load(handle)
    targets = sorted(bundle["models"]) if args.all_targets else MAIN_TARGETS
    _, predictions = predict_from_row(row, model_path, targets)

    if args.output_prefix:
        prefix = Path(args.output_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        row.to_csv(prefix.with_suffix(".descriptors.csv"), index=False)
        predictions.to_csv(prefix.with_suffix(".predictions.csv"), index=False)

    if args.json:
        print(
            json.dumps(
                {
                    "xyz": str(xyz_path),
                    "model": str(model_path),
                    "descriptors": row.iloc[0].to_dict(),
                    "predictions": predictions.to_dict(orient="records"),
                },
                indent=2,
            )
        )
    else:
        print("\nPredicted properties")
        print(predictions[["property", "prediction"]].to_string(index=False))
        print("\nSelected descriptors")
        descriptor_cols = [c for c in MAIN_TARGETS if c in row.columns]
        descriptor_cols = [
            "bla_fragment_mean",
            "contact_region_bla_mean",
            "contact_min_cc_distance",
            "stack_interplane_distance",
            "stack_lateral_slip",
            "stack_plane_normal_angle_deg",
            "projected_pi_overlap_area",
            "projected_pi_overlap_fraction_min",
            "n_interfragment_c_contacts_3p4",
            "n_interfragment_c_contacts_3p6",
            "n_interfragment_c_contacts_4p0",
        ]
        print(row[[c for c in descriptor_cols if c in row.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
