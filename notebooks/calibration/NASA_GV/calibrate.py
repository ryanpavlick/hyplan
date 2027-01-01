"""NASA G-V (NASA 95, JSC) calibration from IWG1 sorties.

Gulfstream V high-altitude long-range jet, NASA 95, operated from
NASA Johnson Space Center.  Typical cruise FL410-FL510, certified
ceiling FL510.

Source: per-sortie IWG1 files split from the local
``n95na_alltracks*.csv`` deliveries, prefix ``n95_*.txt`` under
``data/NASA_GV/``.

Per-phase TAS schedule targets — climb anchored at SL with rotation
TAS, cruise from sea level to FL510, descent anchored at SL
approach TAS.

Run from repo root::

    python -m notebooks.calibration.NASA_GV.calibrate
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import (
    apply_sortie_filters,
    label_phases,
    per_bin,
    schedule_pts,
    summary_table,
    tas_per_bin,
)

from hyplan.aircraft import load_iwg1, trim_ground_taxi

GV_GLOB = "data/NASA_GV/n95_*.txt"

ACTIVE_VS_THR_FPM = 1500.0
MIN_DUR_MIN = 60
MAX_DUR_MIN = 600
MIN_PEAK_ALT_FT = 30000
MAX_PEAK_ALT_FT = 55000
TARGET_ALTS_FT = (0, 10000, 20000, 30000, 40000, 50000)

CLIMB_TARGET_ALTS_FT = (10000, 20000, 30000, 40000, 45000, 50000)
# Low levels are included so that low flights do not get the high-altitude speed.
# Each target has cruise data from at least 20 flights, except at the very top.
CRUISE_TARGET_ALTS_FT = (0, 5000, 10000, 20000, 30000, 35000, 41000, 45000, 47000, 49000, 51000)
DESCENT_TARGET_ALTS_FT = (10000, 20000, 30000, 40000, 45000, 50000)

ROTATION_TAS_KT = 150
APPROACH_ANCHOR_TAS_KT = 150

CEILING_FT = 51000
CEILING_VS_FPM = 500.0


def load_sorties() -> dict[str, pd.DataFrame]:
    paths = sorted(Path(".").glob(GV_GLOB))
    print(f"  scanning {len(paths)} IWG1 files (n95)")

    sorties: dict[str, pd.DataFrame] = {}
    skipped: list[tuple[str, str]] = []
    for p in paths:
        try:
            raw = load_iwg1(p)
            a = trim_ground_taxi(raw)
        except Exception as e:
            skipped.append((p.stem, f"load fail: {e}"))
            continue
        kept, reason = apply_sortie_filters(
            a,
            min_dur_min=MIN_DUR_MIN, max_dur_min=MAX_DUR_MIN,
            min_peak_alt_ft=MIN_PEAK_ALT_FT, max_peak_alt_ft=MAX_PEAK_ALT_FT,
        )
        if kept is None:
            skipped.append((p.stem, reason or "?"))
            continue
        sorties[p.stem] = label_phases(kept)

    summary_table(
        sorties, skipped,
        source_label="NASA G-V (NASA 95): n95na_alltracks delivery",
        print_it=False,
        manifest_path="data/NASA_GV/calibration_manifest.csv",
    )
    print(f"  loaded {len(sorties)} sorties, skipped {len(skipped)}")
    return sorties


def main() -> None:
    print("NASA G-V calibration (NASA 95 / JSC)")
    print("=" * 70)
    sorties = load_sorties()
    if not sorties:
        raise SystemExit("no sorties loaded")

    climb_bins = per_bin(sorties, "climb", +1, ACTIVE_VS_THR_FPM,
                         n_min=30, extra_cols=("tas_kt",))
    desc_bins = per_bin(sorties, "descent", -1, ACTIVE_VS_THR_FPM,
                        n_min=30, extra_cols=("tas_kt",))
    cruise_tas = tas_per_bin(sorties, ("cruise",), n_min=200)
    climb_tas = tas_per_bin(sorties, ("climb",), n_min=200)
    desc_tas = tas_per_bin(sorties, ("descent",), n_min=200)

    print("\nCLIMB VS bins (active VS >= 1500 fpm):")
    print(climb_bins.to_string(index=False))
    print("\nDESCENT VS bins:")
    print(desc_bins.to_string(index=False))
    print("\nCRUISE TAS bins:")
    print(cruise_tas.to_string(index=False))

    climb_pts = [(0, ROTATION_TAS_KT), *schedule_pts(climb_tas, CLIMB_TARGET_ALTS_FT, n_min=200)]
    cruise_pts = schedule_pts(cruise_tas, CRUISE_TARGET_ALTS_FT, n_min=200)
    descent_pts = [(0, APPROACH_ANCHOR_TAS_KT), *schedule_pts(desc_tas, DESCENT_TARGET_ALTS_FT, n_min=200)]
    print(f"\nClimb TAS schedule:   {climb_pts}")
    print(f"Cruise TAS schedule:  {cruise_pts}")
    print(f"Descent TAS schedule: {descent_pts}")

    climb_profile_pts: list[tuple[int, float]] = []
    for _, r in climb_bins.iterrows():
        if 0 <= r["alt_bin_ft"] < CEILING_FT:
            climb_profile_pts.append((int(r["alt_bin_ft"]), float(r["vs_med"])))
    climb_profile_pts.append((CEILING_FT, CEILING_VS_FPM))

    descent_profile_pts: list[tuple[int, float]] = []
    for _, r in desc_bins.iterrows():
        if 0 <= r["alt_bin_ft"] < CEILING_FT:
            descent_profile_pts.append(
                (int(r["alt_bin_ft"]), abs(float(r["vs_med"]))),
            )
    descent_profile_pts = sorted(descent_profile_pts)

    approach_tas: list[float] = []
    for a in sorties.values():
        floor = a["altitude"].min()
        sub = a[(a["altitude"] - floor < 500)
                & (a["altitude"] - floor > 50)
                & (a["vertical_rate"] < -200)]
        if not sub.empty and sub["tas_kt"].notna().any():
            approach_tas.append(float(sub["tas_kt"].median()))
    ap_s = pd.Series(approach_tas).dropna()
    approach_kt = float(ap_s.median()) if len(ap_s) else float("nan")

    peaks = pd.Series([float(a["altitude"].max()) for a in sorties.values()])
    ceiling = float(peaks.quantile(0.99))

    rolls: list[pd.Series] = []
    for a in sorties.values():
        if "roll_deg" in a.columns:
            r = a["roll_deg"].abs()
            rolls.append(r[r > 5.0])
    all_banks = pd.concat(rolls).dropna() if rolls else pd.Series(dtype=float)
    roll_p90 = float(all_banks.quantile(0.90)) if len(all_banks) else float("nan")

    print(f"\nApproach TAS median:        {approach_kt:.0f} kt (n={len(ap_s)})")
    print(f"Service ceiling (op-p99):   {ceiling:.0f} ft")
    if len(all_banks):
        print(f"Bank angle p90 (|roll|>5°): {roll_p90:.1f}° "
              f"(n={len(all_banks):,} fixes)")

    from notebooks.calibration._common import apply_calibration_to_profile

    print()
    print("=" * 70)
    path = apply_calibration_to_profile(
        "nasa_gv",
        # These flights rarely went above 45,000 ft; the aircraft can reach 51,000 ft.
        service_ceiling_ft=51000,
        approach_speed_kt=int(round(approach_kt)),
        climb_pts=climb_pts,
        cruise_pts=cruise_pts,
        descent_pts=descent_pts,
        climb_profile_pts=climb_profile_pts,
        descent_profile_pts=descent_profile_pts,
        max_bank_deg=(max(30.0, round(roll_p90)) if len(all_banks) else 30.0),
    )
    print(f"Wrote calibrated profile to {path}")
    print(f"  fit n_sorties={len(sorties)}")


if __name__ == "__main__":
    main()
