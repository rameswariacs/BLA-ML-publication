#!/usr/bin/env python3
"""Train seven-target models with four structural asymmetry descriptors and blind-test a cross dimer."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import statistics
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/home/rb1820/BLA-ML")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = ROOT / "RunScripts_plus_CPBP"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bla_gap_ml as core
from cross_dimer_descriptor_pipeline import monomer_descriptors
from orca_somo_bla_analysis import parse_orca_output

OUT = ROOT / "Unified_7Target_StructuralAsymmetry_plus_CPBP"
BASE_INPUT = ROOT / "Unified_7Target_TripletAware_plus_CPBP/ALL_SYSTEMS_7target_triplet_aware.csv"
CASE_DIR = ROOT / "CrossDimers/phenalenyl_olympicenyl"
RANDOM_STATE = 42

BASE_FEATURES = [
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
ASYM_FEATURES = [
    "pi_projected_area_ratio_min_over_max",
    "delta_overlap_fraction",
    "delta_contact_atoms_3p4",
    "delta_contact_region_bla",
]
ALL_FEATURES = BASE_FEATURES + ASYM_FEATURES

FEATURE_GROUPS = {
    "base_15": BASE_FEATURES,
    "structural_asymmetry_4": ASYM_FEATURES,
    "base_15_plus_structural_asymmetry_4": ALL_FEATURES,
}

TARGETS = [
    "target_somo_stabilization_mev",
    "target_interaction_energy_kcal_mol",
    "target_frontier_gap_ev",
    "target_somo_somo_coupling_proxy_mev",
    "target_singlet_triplet_gap_kcal_mol",
    "target_somo_somo_raw_signed_kcal_mol",
    "target_somo_somo_elst_corrected_signed_kcal_mol",
]
BS_TARGETS = TARGETS[:4]
TARGET_LABELS = {
    "target_somo_stabilization_mev": "SOMO stabilization (meV)",
    "target_interaction_energy_kcal_mol": "Interaction energy (kcal/mol)",
    "target_frontier_gap_ev": "Spin-min frontier gap (eV)",
    "target_somo_somo_coupling_proxy_mev": "SOMO splitting / 2 (meV)",
    "target_singlet_triplet_gap_kcal_mol": "E_ST (kcal/mol)",
    "target_somo_somo_raw_signed_kcal_mol": "Raw E_SOMO-SOMO (kcal/mol)",
    "target_somo_somo_elst_corrected_signed_kcal_mol": "Corrected E_SOMO-SOMO (kcal/mol)",
}
COLORS = {"phenalenyl": "#0072B2", "olympicenyl": "#D55E00", "fluorenyl": "#009E73", "CPBP": "#CC79A7"}


def fragment_sets(labels: dict[int, int]) -> list[set[int]]:
    fragments = sorted(set(labels.values()), key=lambda f: sum(v == f for v in labels.values()), reverse=True)
    return [{idx for idx, label in labels.items() if label == frag} for frag in fragments[:2]]


def contact_local_bla_for_fragment(
    frag: set[int],
    cc_edges: list[tuple[int, int, float]],
    close_atoms: set[int],
) -> float:
    edges = [(i, j, d) for i, j, d in cc_edges if i in frag and j in frag and (i in close_atoms or j in close_atoms)]
    if len(edges) < 4:
        return math.nan
    lengths = [d for _, _, d in edges]
    med = statistics.median(lengths)
    short = [d for d in lengths if d <= med]
    long = [d for d in lengths if d > med]
    if not short or not long:
        return math.nan
    return float(np.mean(long) - np.mean(short))


def structural_asymmetry_descriptors(xyz_path: Path) -> dict[str, float]:
    atomic_numbers, coords = core.read_xyz(xyz_path)
    bonds = core.build_bonds(atomic_numbers, coords)
    pi_nodes, _ = core.choose_pi_atom_indices(atomic_numbers, coords, bonds, None)
    carbon_nodes, cc_edges, _ = core.carbon_graph(atomic_numbers, bonds, allowed_nodes=pi_nodes)
    labels = core.fragment_labels(carbon_nodes, cc_edges)
    frags = fragment_sets(labels)
    out = {name: math.nan for name in ASYM_FEATURES}
    if len(frags) < 2:
        return out
    frag_a, frag_b = frags[0], frags[1]
    carbon_a = [idx for idx in frag_a if atomic_numbers[idx] == 6]
    carbon_b = [idx for idx in frag_b if atomic_numbers[idx] == 6]
    if not carbon_a or not carbon_b:
        return out
    raw = core.descriptor_from_atoms(atomic_numbers, coords, {"id": xyz_path.stem})
    area_a = float(raw.get("pi_projected_area_frag1", math.nan))
    area_b = float(raw.get("pi_projected_area_frag2", math.nan))
    overlap = float(raw.get("projected_pi_overlap_area", math.nan))
    if np.isfinite(area_a) and np.isfinite(area_b) and max(area_a, area_b) > 0:
        out["pi_projected_area_ratio_min_over_max"] = min(area_a, area_b) / max(area_a, area_b)
    if np.isfinite(overlap) and area_a > 0 and area_b > 0:
        out["delta_overlap_fraction"] = abs(overlap / area_a - overlap / area_b)
    close_a: set[int] = set()
    close_b: set[int] = set()
    for i in carbon_a:
        d = np.linalg.norm(coords[carbon_b] - coords[i], axis=1)
        if bool(np.any(d <= 3.4)):
            close_a.add(i)
    for j in carbon_b:
        d = np.linalg.norm(coords[carbon_a] - coords[j], axis=1)
        if bool(np.any(d <= 3.4)):
            close_b.add(j)
    out["delta_contact_atoms_3p4"] = float(abs(len(close_a) - len(close_b)))
    bla_a = contact_local_bla_for_fragment(frag_a, cc_edges, close_a)
    bla_b = contact_local_bla_for_fragment(frag_b, cc_edges, close_b)
    if np.isfinite(bla_a) and np.isfinite(bla_b):
        out["delta_contact_region_bla"] = abs(bla_a - bla_b)
    return out


def main_descriptor_row(xyz_path: Path, row_id: str | None = None) -> dict[str, Any]:
    atomic_numbers, coords = core.read_xyz(xyz_path)
    raw = core.descriptor_from_atoms(atomic_numbers, coords, {"id": row_id or xyz_path.stem, "xyz_file": str(xyz_path)})
    bonds = core.build_bonds(atomic_numbers, coords)
    pi_nodes, _ = core.choose_pi_atom_indices(atomic_numbers, coords, bonds, None)
    carbon_nodes, cc_edges, _ = core.carbon_graph(atomic_numbers, bonds, allowed_nodes=pi_nodes)
    labels = core.fragment_labels(carbon_nodes, cc_edges)
    frags = fragment_sets(labels)
    frag1 = raw.get("frag1_bla_long_minus_short")
    frag2 = raw.get("frag2_bla_long_minus_short")
    out: dict[str, Any] = {
        "id": row_id or xyz_path.stem,
        "xyz_file": str(xyz_path),
        "bla_fragment_mean": 0.5 * (float(frag1) + float(frag2)) if frag1 is not None and frag2 is not None else math.nan,
        "contact_min_cc_distance": raw.get("min_intermonomer_cc_distance"),
        "stack_interplane_distance": raw.get("interplane_distance"),
        "stack_lateral_slip": raw.get("lateral_slip"),
        "stack_plane_normal_angle_deg": raw.get("plane_normal_angle_deg"),
        "contact_interfragment_distance_std": raw.get("interfragment_carbon_distance_std"),
        "projected_pi_overlap_area": raw.get("projected_pi_overlap_area"),
        "projected_pi_overlap_fraction_min": raw.get("projected_pi_overlap_fraction_min"),
        "pi_projected_area_mean": raw.get("pi_projected_area_mean"),
        "has_intermonomer_cc_sigma_bond": raw.get("has_intermonomer_cc_sigma_bond"),
    }
    out.update(structural_asymmetry_descriptors(xyz_path))
    # Reuse the contact counting policy from the final model.
    out.update(
        {
            "contact_region_bla_mean": math.nan,
            "n_interfragment_c_contacts_3p4": 0.0,
            "n_interfragment_c_contacts_3p6": 0.0,
            "n_interfragment_c_contacts_4p0": 0.0,
            "mean_top10_closest_c_distances": math.nan,
            "contact_density_3p6_per_overlap_area": math.nan,
        }
    )
    if len(frags) >= 2:
        carbon_a = [idx for idx in frags[0] if atomic_numbers[idx] == 6]
        carbon_b = [idx for idx in frags[1] if atomic_numbers[idx] == 6]
        dists = [core.norm(coords[i] - coords[j]) for i in carbon_a for j in carbon_b]
        if dists:
            out["n_interfragment_c_contacts_3p4"] = float(sum(d <= 3.4 for d in dists))
            out["n_interfragment_c_contacts_3p6"] = float(sum(d <= 3.6 for d in dists))
            out["n_interfragment_c_contacts_4p0"] = float(sum(d <= 4.0 for d in dists))
            out["mean_top10_closest_c_distances"] = float(np.mean(sorted(dists)[: min(10, len(dists))]))
            area = out["projected_pi_overlap_area"]
            if area and float(area) > 1e-8:
                out["contact_density_3p6_per_overlap_area"] = out["n_interfragment_c_contacts_3p6"] / float(area)
        close_atoms = set()
        for i in carbon_a:
            if any(core.norm(coords[i] - coords[j]) <= 3.4 for j in carbon_b):
                close_atoms.add(i)
        for j in carbon_b:
            if any(core.norm(coords[i] - coords[j]) <= 3.4 for i in carbon_a):
                close_atoms.add(j)
        contact_edges = [(i, j, d) for i, j, d in cc_edges if i in close_atoms or j in close_atoms]
        if len(contact_edges) >= 4:
            lengths = [d for _, _, d in contact_edges]
            med = statistics.median(lengths)
            short = [d for d in lengths if d <= med]
            long = [d for d in lengths if d > med]
            if short and long:
                out["contact_region_bla_mean"] = float(np.mean(long) - np.mean(short))
    return out


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def make_models(family: str) -> dict[str, Any]:
    if family == "extra_trees":
        return {
            "extra_trees": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        ExtraTreesRegressor(
                            n_estimators=500,
                            min_samples_leaf=2,
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
        }
    specs = [
        ("mlp_64_32_16_a1e-4", (64, 32, 16), 1e-4),
        ("mlp_64_32_16_a1e-3", (64, 32, 16), 1e-3),
        ("mlp_128_64_32_a1e-4", (128, 64, 32), 1e-4),
        ("mlp_128_64_32_a1e-3", (128, 64, 32), 1e-3),
        ("mlp_64_64_32_16_a1e-4", (64, 64, 32, 16), 1e-4),
        ("mlp_32_16_a1e-4", (32, 16), 1e-4),
    ]
    out = {}
    for name, hidden, alpha in specs:
        regressor = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("x_scaler", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=hidden,
                        activation="relu",
                        solver="adam",
                        alpha=alpha,
                        batch_size=64,
                        learning_rate_init=1e-3,
                        max_iter=900,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=30,
                        tol=1e-5,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        out[name] = TransformedTargetRegressor(regressor=regressor, transformer=StandardScaler())
    return out


def plot_correlations(pred: pd.DataFrame, out_dir: Path, label: str) -> None:
    plot_dir = out_dir / "correlation_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for target in TARGETS:
        frame = pred[pred.target.eq(target)].copy()
        if frame.empty:
            continue
        y = frame["true"].to_numpy()
        yp = frame["cv_prediction"].to_numpy()
        m = metric_dict(y, yp)
        pearson = stats.pearsonr(y, yp).statistic if len(y) > 2 else math.nan
        rows.append({"target": target, "n": len(frame), "pearson_r": pearson, **m})
        lo = float(min(np.min(y), np.min(yp)))
        hi = float(max(np.max(y), np.max(yp)))
        pad = 0.06 * (hi - lo) if hi > lo else 1.0
        fig, ax = plt.subplots(figsize=(6.6, 4.25))
        for system, g in frame.groupby("system"):
            ax.scatter(g["true"], g["cv_prediction"], s=20, alpha=0.82, color=COLORS.get(system, "#666"), label=system)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#444", lw=1)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel(f"DFT {TARGET_LABELS.get(target, target)}")
        ax.set_ylabel(f"{label} predicted {TARGET_LABELS.get(target, target)}")
        ax.text(1.03, 0.98, f"$R^2$ = {m['r2']:.2f}\nMAE = {m['mae']:.2f}\nRMSE = {m['rmse']:.2f}", transform=ax.transAxes, va="top", ha="left", fontsize=8)
        ax.grid(color="#E8EAED", lw=0.7)
        ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(1.03, 0.02))
        fig.subplots_adjust(left=0.14, right=0.68, bottom=0.16, top=0.94)
        safe = target.replace("target_", "")
        fig.savefig(plot_dir / f"{safe}_predicted_vs_dft.png", dpi=500)
        fig.savefig(plot_dir / f"{safe}_predicted_vs_dft.pdf")
        plt.close(fig)
    pd.DataFrame(rows).to_csv(plot_dir / "plot_metrics.csv", index=False)


def feature_importance(family: str, target: str, model: Any, features: list[str], x: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    if family == "extra_trees":
        return pd.DataFrame({"target": target, "feature": features, "importance": model.named_steps["model"].feature_importances_})
    result = permutation_importance(model, x, y, n_repeats=15, random_state=RANDOM_STATE, scoring="neg_mean_absolute_error", n_jobs=1)
    return pd.DataFrame({"target": target, "feature": features, "importance": result.importances_mean, "importance_std": result.importances_std})


def plot_importance(fi: pd.DataFrame, out_dir: Path, family: str) -> None:
    plot_dir = out_dir / "feature_importance_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for target, g in fi.groupby("target"):
        top = g.sort_values("importance", ascending=True).tail(15)
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        ax.barh(top["feature"], top["importance"], color="#4C78A8")
        ax.set_title(TARGET_LABELS.get(target, target), fontsize=11)
        ax.grid(axis="x", color="#E8EAED", lw=0.7)
        fig.tight_layout()
        safe = target.replace("target_", "")
        fig.savefig(plot_dir / f"{safe}_{family}_feature_importance.png", dpi=500)
        fig.savefig(plot_dir / f"{safe}_{family}_feature_importance.pdf")
        plt.close(fig)


def train_family(df: pd.DataFrame, family: str) -> None:
    out_dir = OUT / family
    model_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    models = make_models(family)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    summary, preds, fi_rows, individual = [], [], [], []
    bundle = {"models": {}, "feature_groups": FEATURE_GROUPS, "targets": TARGETS}
    for target in TARGETS:
        if target not in df.columns:
            continue
        keep = df[target].notna()
        if keep.sum() < 20 or df.loc[keep, target].nunique() < 2:
            continue
        y = df.loc[keep, target].astype(float)
        best = None
        best_mae = float("inf")
        for group, features0 in FEATURE_GROUPS.items():
            features = [f for f in features0 if f in df.columns]
            x = df.loc[keep, features]
            for model_name, estimator in models.items():
                pred = cross_val_predict(clone(estimator), x, y, cv=cv)
                m = metric_dict(y.to_numpy(), pred)
                row = {"target": target, "model_family": family, "model": model_name, "feature_group": group, "n_samples": len(y), "n_features": len(features), **m}
                summary.append(row)
                if m["mae"] < best_mae:
                    best_mae = m["mae"]
                    best = {"row": row, "pred": pred, "features": features, "estimator": estimator}
        assert best is not None
        final = clone(best["estimator"])
        final.fit(df.loc[keep, best["features"]], y)
        bundle["models"][target] = {"feature_group": best["row"]["feature_group"], "model_name": best["row"]["model"], "features": best["features"], "cv_metrics": best["row"], "model": final}
        for idx, pv in zip(df.loc[keep].index, best["pred"]):
            preds.append({"id": df.loc[idx, "id"], "system": df.loc[idx, "system"], "orca_index": int(df.loc[idx, "orca_index"]), "target": target, "model_family": family, "model": best["row"]["model"], "feature_group": best["row"]["feature_group"], "true": float(df.loc[idx, target]), "cv_prediction": float(pv), "residual": float(df.loc[idx, target] - pv)})
        fi = feature_importance(family, target, final, best["features"], df.loc[keep, best["features"]], y)
        fi["model_family"] = family
        fi["best_model"] = best["row"]["model"]
        fi["best_feature_group"] = best["row"]["feature_group"]
        fi_rows.extend(fi.to_dict("records"))
    summary_df = pd.DataFrame(summary).sort_values(["target", "mae", "rmse"])
    pred_df = pd.DataFrame(preds)
    fi_df = pd.DataFrame(fi_rows)
    summary_df.to_csv(out_dir / f"{family}_cv_summary.csv", index=False)
    pred_df.to_csv(out_dir / f"{family}_cv_predictions.csv", index=False)
    fi_df.to_csv(out_dir / f"{family}_feature_importance.csv", index=False)
    if not pred_df.empty:
        for (system, target), g in pred_df.groupby(["system", "target"]):
            if len(g) >= 5:
                first = g.iloc[0]
                individual.append({"system": system, "target": target, "model_family": family, "model": first["model"], "feature_group": first["feature_group"], "n_samples": len(g), **metric_dict(g["true"].to_numpy(), g["cv_prediction"].to_numpy())})
    pd.DataFrame(individual).sort_values(["target", "system"]).to_csv(out_dir / f"{family}_individual_system_metrics.csv", index=False)
    with (model_dir / f"{family}_structural_asymmetry_models.pkl").open("wb") as handle:
        pickle.dump(bundle, handle)
    (out_dir / f"{family}_metadata.json").write_text(json.dumps({"targets": TARGETS, "feature_groups": FEATURE_GROUPS, "best_models": {k: {"model": v["model_name"], "feature_group": v["feature_group"], "features": v["features"], "cv_metrics": v["cv_metrics"]} for k, v in bundle["models"].items()}}, indent=2))
    plot_correlations(pred_df, out_dir, "Extra Trees" if family == "extra_trees" else "MLP")
    plot_importance(fi_df, out_dir, family)
    print(f"\nBest {family}")
    print(summary_df.groupby("target", as_index=False).first()[["target", "feature_group", "model", "n_samples", "mae", "rmse", "r2"]].round(4).to_string(index=False))


def augment_homodimer_table() -> pd.DataFrame:
    df = pd.read_csv(BASE_INPUT)
    rows = []
    for _, row in df.iterrows():
        xyz = Path(row["xyz_file"])
        if not xyz.is_absolute():
            xyz = ROOT / xyz
        try:
            rows.append(structural_asymmetry_descriptors(xyz))
        except Exception as exc:
            rows.append({name: math.nan for name in ASYM_FEATURES} | {"asymmetry_descriptor_error": repr(exc)})
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "ALL_SYSTEMS_7target_structural_asymmetry.csv", index=False)
    return out


def natural_idx(path: Path) -> int:
    try:
        return int(path.stem.split("_")[-1])
    except Exception:
        return 10**9


def cross_xyz_files(case_dir: Path) -> list[Path]:
    return sorted(case_dir.glob("orca_*/str_*.xyz"), key=natural_idx)


def predict_cross(case_dir: Path) -> None:
    out_dir = OUT / "CrossDimer_BlindTest_phenalenyl_olympicenyl"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundles = {}
    for fam in ["extra_trees", "mlp"]:
        with (OUT / fam / "models" / f"{fam}_structural_asymmetry_models.pkl").open("rb") as handle:
            bundles[fam] = pickle.load(handle)
    descs, preds, failures = [], [], []
    for xyz in cross_xyz_files(case_dir):
        idx = natural_idx(xyz)
        row_id = f"{case_dir.name}_orca_{idx}"
        try:
            desc = main_descriptor_row(xyz, row_id=row_id)
            desc.update({"cross_system": case_dir.name, "orca_index": idx})
            descs.append(desc)
            x = pd.DataFrame([desc])
            for fam, bundle in bundles.items():
                for target, item in bundle["models"].items():
                    features = item["features"]
                    preds.append({"id": row_id, "cross_system": case_dir.name, "orca_index": idx, "model_family": fam, "target": target, "prediction": float(item["model"].predict(x[features])[0]), "model": item["model_name"], "feature_group": item["feature_group"]})
        except Exception as exc:
            failures.append({"id": row_id, "xyz": str(xyz), "error": repr(exc)})
    pd.DataFrame(descs).to_csv(out_dir / "blind_xyz_descriptors_with_structural_asymmetry.csv", index=False)
    pd.DataFrame(preds).to_csv(out_dir / "blind_predictions_with_structural_asymmetry.csv", index=False)
    pd.DataFrame(failures).to_csv(out_dir / "blind_prediction_failures.csv", index=False)
    (out_dir / "blind_prediction_manifest.json").write_text(json.dumps({"case_dir": str(case_dir), "n_xyz": len(cross_xyz_files(case_dir)), "n_descriptor_rows": len(descs), "n_prediction_rows": len(preds), "n_failures": len(failures), "blind_protocol": "Predictions are generated from str_n.xyz structural descriptors only before DFT scoring."}, indent=2))


def score_cross(case_dir: Path) -> None:
    out_dir = OUT / "CrossDimer_BlindTest_phenalenyl_olympicenyl"
    pred = pd.read_csv(out_dir / "blind_predictions_with_structural_asymmetry.csv")
    mon_a = monomer_descriptors(case_dir / "Monomer_A", "monomer_a")
    mon_b = monomer_descriptors(case_dir / "Monomer_B", "monomer_b")
    monomer_energy_sum = float(mon_a["monomer_a_scf_energy_hartree"]) + float(mon_b["monomer_b_scf_energy_hartree"])
    monomer_somo_mean = 0.5 * (float(mon_a["monomer_a_highest_somo_ev"]) + float(mon_b["monomer_b_highest_somo_ev"]))
    targets, failures = [], []
    for xyz in cross_xyz_files(case_dir):
        idx = natural_idx(xyz)
        row_id = f"{case_dir.name}_orca_{idx}"
        out = xyz.parent / f"orca_{idx}.out"
        try:
            parsed = parse_orca_output(out)
            alpha_gap = float(parsed["alpha_frontier_gap_ev"])
            beta_gap = float(parsed["beta_frontier_gap_ev"])
            alpha_shift = (float(parsed["alpha_somo_ev"]) - monomer_somo_mean) * 1000.0
            beta_shift = (float(parsed["beta_somo_ev"]) - monomer_somo_mean) * 1000.0
            targets.append({"id": row_id, "cross_system": case_dir.name, "orca_index": idx, "target_interaction_energy_kcal_mol": (float(parsed["scf_energy_hartree"]) - monomer_energy_sum) * core.HARTREE_TO_KCAL_MOL, "target_frontier_gap_ev": min(alpha_gap, beta_gap), "target_somo_somo_coupling_proxy_mev": 0.5 * float(parsed["alpha_beta_somo_splitting_mev"]), "target_somo_stabilization_mev": -0.5 * (alpha_shift + beta_shift)})
        except Exception as exc:
            failures.append({"id": row_id, "orca_index": idx, "error": repr(exc)})
    tdf = pd.DataFrame(targets)
    tdf.to_csv(out_dir / "dft_targets_from_bs_orca.csv", index=False)
    pd.DataFrame(failures).to_csv(out_dir / "dft_target_extraction_failures.csv", index=False)
    comp = pred.merge(tdf, on=["id", "cross_system", "orca_index"], how="inner")
    metrics, details = [], []
    for (fam, target), g in comp.groupby(["model_family", "target"]):
        if target not in BS_TARGETS:
            continue
        y = g[target].to_numpy(float)
        yp = g["prediction"].to_numpy(float)
        metrics.append({"model_family": fam, "target": target, "property": TARGET_LABELS[target], "n": len(g), **metric_dict(y, yp), "bias_mean_pred_minus_dft": float(np.mean(yp - y)), "dft_mean": float(np.mean(y)), "prediction_mean": float(np.mean(yp)), "pearson_r": float(stats.pearsonr(y, yp).statistic), "spearman_r": float(stats.spearmanr(y, yp).statistic)})
        keep = g[["id", "cross_system", "orca_index", "model_family", "target", "prediction", target]].rename(columns={target: "dft"})
        keep["residual_pred_minus_dft"] = keep["prediction"] - keep["dft"]
        details.append(keep)
    mdf = pd.DataFrame(metrics).sort_values(["target", "model_family"])
    mdf.to_csv(out_dir / "blind_prediction_vs_dft_metrics.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(out_dir / "blind_prediction_vs_dft_details.csv", index=False)
    plot_dir = out_dir / "prediction_vs_dft_plots"
    plot_dir.mkdir(exist_ok=True)
    for target in BS_TARGETS:
        frame = comp[comp.target.eq(target)]
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        lo, hi = float("inf"), float("-inf")
        for fam, g in frame.groupby("model_family"):
            y = g[target].to_numpy(float)
            yp = g["prediction"].to_numpy(float)
            lo, hi = min(lo, y.min(), yp.min()), max(hi, y.max(), yp.max())
            ax.scatter(y, yp, s=18, alpha=0.78, label=fam)
        pad = 0.06 * (hi - lo) if hi > lo else 1.0
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#444", lw=1)
        ax.set_xlabel(f"DFT {TARGET_LABELS[target]}")
        ax.set_ylabel(f"Blind ML predicted {TARGET_LABELS[target]}")
        ax.grid(color="#E8EAED", lw=0.7)
        ax.legend(frameon=False)
        fig.tight_layout()
        safe = target.replace("target_", "")
        fig.savefig(plot_dir / f"{safe}_blind_prediction_vs_dft.png", dpi=500)
        fig.savefig(plot_dir / f"{safe}_blind_prediction_vs_dft.pdf")
        plt.close(fig)
    (out_dir / "blind_scoring_manifest.json").write_text(json.dumps({"case_dir": str(case_dir), "n_targets": len(tdf), "n_target_failures": len(failures), "metrics_csv": str(out_dir / "blind_prediction_vs_dft_metrics.csv")}, indent=2))
    print("\nCross-dimer blind scoring")
    print(mdf.round(4).to_string(index=False))


def run_all() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = augment_homodimer_table()
    manifest = {"input": str(BASE_INPUT), "output": str(OUT), "n_rows": len(df), "targets": TARGETS, "base_features": BASE_FEATURES, "asymmetry_features": ASYM_FEATURES, "feature_groups": FEATURE_GROUPS}
    (OUT / "structural_asymmetry_manifest.json").write_text(json.dumps(manifest, indent=2))
    train_family(df, "extra_trees")
    train_family(df, "mlp")
    predict_cross(CASE_DIR)
    score_cross(CASE_DIR)
    print(f"\nComplete: {OUT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all"], default="all")
    args = parser.parse_args()
    run_all()


if __name__ == "__main__":
    main()
