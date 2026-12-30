"""
replicate.py — One-shot replication of protocol v6 on other countries
=======================================================================
Runs the EXACT training protocol frozen on the US data (same features,
hyperparameters, candidates, selection rule, threshold method and calibration;
nothing is re-tuned) on the Canada and Great Britain files of the same Kaggle
dataset. v6 (handbook 9b) was their first, one-shot use; v7 (9c) used them a
second time, for the calibration verdict. Whatever this shows is reported.

Run:
    python data_loader.py --kaggle CA GB     # ~201 MB archive; keeps only CA/GB files
    python src/replicate.py                  # or: python src/replicate.py CA

Outputs:
    data/replication_<REGION>.json   (one summary per region; no model is saved)
"""

import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_DIR
from src.io_utils import atomic_write
from src.train import run_pipeline, BASELINE_NAME


def replicate(region: str, data_dir: Path = DATA_DIR, verbose: bool = True) -> dict:
    """Run the frozen protocol on one region and return its summary (plus a compact verdict block)."""
    from data_loader import load_kaggle_dataset, kaggle_region_files
    csv_name, json_name = kaggle_region_files(region)
    csv, js = Path(data_dir) / csv_name, Path(data_dir) / json_name
    if not csv.exists():
        raise FileNotFoundError(f"{csv} not found. Run `python data_loader.py --kaggle {region.upper()}` first.")
    raw = load_kaggle_dataset(csv, js if js.exists() else None)
    run = run_pipeline(verbose=verbose, raw=raw, source=f"kaggle-{region.upper()}")
    s = run["summary"]
    s.pop("platform_history", None)      # only the deployed US model is served
    dep = s["deployed_model"]
    gain = s["bootstrap"]["results"][dep][f"diff_vs_{BASELINE_NAME}"]
    cal = s["calibration"]
    s["replication"] = {
        "region": region.upper(),
        "selected_model": dep,
        "test_auc": s["models"][dep]["test_auc"], "test_auc_ci": s["bootstrap"]["results"][dep]["auc_ci"],
        "test_ap": s["models"][dep]["test_ap"], "test_ap_ci": s["bootstrap"]["results"][dep]["ap_ci"],
        "baseline_auc": s["category_baseline"]["test_auc"], "baseline_ap": s["category_baseline"]["test_ap"],
        "gain_auc_ci": gain["auc"]["ci"], "gain_ap_ci": gain["ap"]["ci"],
        "beats_baseline": bool(gain["auc"]["ci"][0] > 0 and gain["ap"]["ci"][0] > 0),
        "brier_vs_constant": [cal["brier"], cal["brier_constant_base_rate"]],
        "new_channels_pred_vs_actual": [cal.get("new_channels", {}).get("mean_predicted"),
                                        cal.get("new_channels", {}).get("actual_rate")],
        "established_pred_vs_actual": [cal.get("established_channels", {}).get("mean_predicted"),
                                       cal.get("established_channels", {}).get("actual_rate")],
        "walk_forward_pooled": s.get("walk_forward", {}).get("pooled"),
        "brier_raw_vs_shifted": [cal["brier"], s["calibration_shifted"]["brier"]],
        "shifted_new_vs_actual": [s["calibration_shifted"].get("new_channels", {}).get("mean_predicted"),
                                  s["calibration_shifted"].get("new_channels", {}).get("actual_rate")],
        "shifted_established_vs_actual": [
            s["calibration_shifted"].get("established_channels", {}).get("mean_predicted"),
            s["calibration_shifted"].get("established_channels", {}).get("actual_rate")],
    }
    return s


def main(regions=("CA", "GB")) -> dict:
    out = {}
    for region in regions:
        print("=" * 70)
        print(f"  Replication: {region.upper()} (protocol frozen on US data)")
        print("=" * 70)
        s = replicate(region)
        path = DATA_DIR / f"replication_{region.upper()}.json"

        def write(p, s=s):
            with open(p, "w", encoding="utf-8") as f:
                json.dump(s, f, indent=2)
        atomic_write(path, write)
        print(f"\nVerdict block: {json.dumps(s['replication'], indent=1)}")
        print(f"Saved {path.name}\n")
        out[region.upper()] = s
    return out


if __name__ == "__main__":
    main([a.upper() for a in sys.argv[1:]] or ["CA", "GB"])
