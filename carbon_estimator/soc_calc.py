"""
soc_calc.py - SOC stock, SOC change, CO2e and uncertainty from farmer-reported soil tests.

No machine learning and no fabricated reference data. Every number comes from the
inputs the farmer enters. If an input needed for a result is missing, that result is
None and a reason is reported (INSUFFICIENT DATA) - never a guessed value.

Formulas
--------
SOC stock (tC/ha) = SOC% x bulk_density(g/cm3) x depth(cm) x (1 - coarse_fragments%/100)
    (derivation: SOC%/100 x BD(Mg/m3) x depth(cm)/100 m x 10,000 m2/ha)
SOC change (tC/ha) = current stock - baseline stock
CO2e (tCO2e)       = SOC change x 44/12 x area_ha          (molar mass CO2 / C)
Standard error of a stock = SE(SOC%) x BD x depth x (1 - CF/100),  SE(SOC%) = SD / sqrt(n)
SE of change = sqrt(SE_baseline^2 + SE_current^2)           (independent samplings)
90% interval = +/- 1.645 x SE;  conservative value = lower bound of that interval.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, asdict
from typing import Optional

CALC_VERSION = "soc-calc-1.0"
C_TO_CO2 = 44.0 / 12.0
Z90_TWO_SIDED = 1.645
MIN_SAMPLES_FOR_UNCERTAINTY = 3


@dataclass
class SoilTest:
    """One soil sampling event (baseline or current) as reported by the farmer."""
    date: str                       # ISO date, e.g. 2024-11-05
    soc_percent: float              # mean SOC concentration, % (lab-measured)
    bulk_density: float             # g/cm3
    depth_cm: float = 30.0
    coarse_fragments_pct: float = 0.0
    n_samples: int = 0              # number of cores/composites behind the mean
    soc_sd_percent: Optional[float] = None   # SD of SOC% across those samples


def _validate(t: SoilTest, label: str) -> list[str]:
    errs = []
    if not (0 < t.soc_percent <= 60):
        errs.append(f"{label}: SOC % must be between 0 and 60.")
    if not (0.2 <= t.bulk_density <= 2.0):
        errs.append(f"{label}: bulk density must be between 0.2 and 2.0 g/cm3.")
    if not (1 <= t.depth_cm <= 100):
        errs.append(f"{label}: sampling depth must be between 1 and 100 cm.")
    if not (0 <= t.coarse_fragments_pct < 100):
        errs.append(f"{label}: coarse fragments must be 0-99 %.")
    return errs


def soc_stock(t: SoilTest) -> float:
    """SOC stock in tC/ha for one soil test."""
    return t.soc_percent * t.bulk_density * t.depth_cm * (1 - t.coarse_fragments_pct / 100)


def stock_se(t: SoilTest) -> Optional[float]:
    """Standard error of the stock, or None if the farmer gave no sample spread."""
    if t.n_samples < MIN_SAMPLES_FOR_UNCERTAINTY or t.soc_sd_percent is None:
        return None
    se_soc = t.soc_sd_percent / math.sqrt(t.n_samples)
    return se_soc * t.bulk_density * t.depth_cm * (1 - t.coarse_fragments_pct / 100)


def estimate(area_ha: float, baseline: SoilTest, current: SoilTest) -> dict:
    """Run the full calculation. Returns a dict with values, warnings and a status."""
    errors = _validate(baseline, "Baseline") + _validate(current, "Current")
    if not (area_ha and area_ha > 0):
        errors.append("Farm area must be greater than 0 ha.")
    if errors:
        return {"status": "INSUFFICIENT DATA", "errors": errors, "calc_version": CALC_VERSION}

    warnings: list[str] = []
    if baseline.depth_cm != current.depth_cm:
        warnings.append("Sampling depths differ; stocks are not comparable at the same depth.")
    if abs(baseline.bulk_density - current.bulk_density) / baseline.bulk_density > 0.05:
        warnings.append("Bulk density differs by more than 5% between tests. "
                        "A rigorous comparison uses equivalent soil mass; treat the change with caution.")
    try:
        from datetime import date
        years = (date.fromisoformat(current.date) - date.fromisoformat(baseline.date)).days / 365.25
    except ValueError:
        years = None
        warnings.append("A date is not a valid YYYY-MM-DD value; elapsed time unknown.")
    if years is not None:
        if years <= 0:
            return {"status": "INSUFFICIENT DATA",
                    "errors": ["Current test must be dated after the baseline test."],
                    "calc_version": CALC_VERSION}
        if years < 1:
            warnings.append("Less than 1 year between tests; SOC changes slowly, so the result is "
                            "likely dominated by sampling noise.")

    s_base, s_cur = soc_stock(baseline), soc_stock(current)
    d_c = s_cur - s_base                       # tC/ha
    co2e = d_c * C_TO_CO2 * area_ha            # tCO2e for the whole farm

    se_b, se_c = stock_se(baseline), stock_se(current)
    result = {
        "status": "ESTIMATED - FARMER-REPORTED - NOT VERIFIED",
        "calc_version": CALC_VERSION,
        "area_ha": area_ha,
        "years_between_tests": None if years is None else round(years, 2),
        "baseline_soc_stock_tC_ha": round(s_base, 2),
        "current_soc_stock_tC_ha": round(s_cur, 2),
        "soc_change_tC_ha": round(d_c, 2),
        "soc_change_tC_ha_per_year": None if not years else round(d_c / years, 2),
        "co2e_tCO2e": round(co2e, 2),
        "uncertainty": None,
        "conservative_co2e_tCO2e": None,
        "warnings": warnings,
    }

    if se_b is None or se_c is None:
        result["uncertainty_note"] = (
            "INSUFFICIENT DATA for uncertainty: each soil test needs at least "
            f"{MIN_SAMPLES_FOR_UNCERTAINTY} samples and the SD of SOC % across them.")
        return result

    se_change = math.sqrt(se_b ** 2 + se_c ** 2)
    half = Z90_TWO_SIDED * se_change * C_TO_CO2 * area_ha
    result["uncertainty"] = {
        "se_soc_change_tC_ha": round(se_change, 3),
        "co2e_half_width_90pct": round(half, 2),
        "co2e_interval_90pct": [round(co2e - half, 2), round(co2e + half, 2)],
        "method": "SE of SOC% = SD/sqrt(n); propagated to stock; independent samplings combined "
                  "in quadrature; 90% two-sided interval = 1.645 x SE. Bulk density, depth and "
                  "coarse fragments are treated as exact (their error is not included).",
    }
    result["conservative_co2e_tCO2e"] = round(max(0.0, co2e - half), 2)
    if co2e - half <= 0 <= co2e + half:
        warnings.append("The 90% interval includes zero: the change is not statistically "
                        "distinguishable from no change.")
    return result


def evidence_hash(payload: dict) -> str:
    """SHA-256 of the canonical JSON of the inputs + outputs (audit fingerprint)."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def test_to_dict(t: SoilTest) -> dict:
    return asdict(t)
