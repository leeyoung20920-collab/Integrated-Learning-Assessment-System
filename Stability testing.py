import os
import glob
import importlib.util
import io
import contextlib
import itertools
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# ============================================================
# Enhanced threshold sensitivity analysis + bootstrap CI
# Added:
# 1. denser SDR grid
# 2. medium-size joint perturbation matrix
# 3. borderline-station statistics
# ============================================================

ROOT_DIR = r"J:\The Third Paper\UHSLC Data\Results for Modelling"
BASE_CODE_PATH = r"I:\pythontest\pythonProject\The HY—评价体系完整代码.py"

INPUT_DIRS = {
    "ET": os.path.join(ROOT_DIR, "Extra Trees"),
    "GB": os.path.join(ROOT_DIR, "Gradient Boosting"),
    "RF": os.path.join(ROOT_DIR, "Random Forest"),
}

REPORT_DIRS = {
    "ET": os.path.join(ROOT_DIR, "Extra Trees Report"),
    "GB": os.path.join(ROOT_DIR, "Gradient Boosting Report"),
    "RF": os.path.join(ROOT_DIR, "Random Forest Report"),
}

SUMMARY_REPORTS = {
    "ET": os.path.join(ROOT_DIR, "Extra Trees Comprehensive Evaluation Report.xlsx"),
    "GB": os.path.join(ROOT_DIR, "Gradient Boosting Comprehensive Evaluation Report.xlsx"),
    "RF": os.path.join(ROOT_DIR, "Random Forest Comprehensive Evaluation Report.xlsx"),
}

OUTPUT_DIR = os.path.join(ROOT_DIR, "Sensitivity_Enhanced")

RANDOM_SEED = 42
N_BOOTSTRAP = 1000

BASELINE_THRESHOLDS = {
    "peak_underpredict_pct": 70.0,
    "variance_reduction_pct": 25.0,
    "sdr_threshold": 0.75,
    "peak_improvement_pct": 5.0,
    "mid_improvement_pct": 15.0,
    "extreme_improvement_pct": 5.0,
}

# -----------------------------
# A. Single-factor sensitivity
# -----------------------------
SINGLE_FACTOR_GRID = {
    "variance_reduction_pct": [15.0, 20.0, 25.0, 30.0, 35.0],
    "sdr_threshold": [0.68, 0.70, 0.72, 0.74, 0.75, 0.76, 0.78, 0.80, 0.82, 0.85, 0.88],
    "peak_improvement_pct": [0.0, 5.0, 10.0],
    "mid_improvement_pct": [10.0, 15.0, 20.0],
}

# -----------------------------
# B. Original 3-scenario set
# -----------------------------
JOINT_SCENARIOS = {
    "LENIENT": {
        "variance_reduction_pct": 20.0,
        "sdr_threshold": 0.80,
        "peak_improvement_pct": 10.0,
        "mid_improvement_pct": 20.0,
    },
    "BASELINE": {
        "variance_reduction_pct": 25.0,
        "sdr_threshold": 0.75,
        "peak_improvement_pct": 5.0,
        "mid_improvement_pct": 15.0,
    },
    "STRICT": {
        "variance_reduction_pct": 30.0,
        "sdr_threshold": 0.70,
        "peak_improvement_pct": 0.0,
        "mid_improvement_pct": 10.0,
    },
}

# -----------------------------
# C. Medium-size joint matrix
# 3 * 4 * 3 * 3 = 108 scenarios
# -----------------------------
JOINT_MATRIX_GRID = {
    "variance_reduction_pct": [20.0, 25.0, 30.0],
    "sdr_threshold": [0.72, 0.75, 0.78, 0.80],
    "peak_improvement_pct": [0.0, 5.0, 10.0],
    "mid_improvement_pct": [10.0, 15.0, 20.0],
}


def quiet_call(func, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return func(*args, **kwargs)


def load_base_module(base_code_path: str):
    if not os.path.exists(base_code_path):
        raise FileNotFoundError(f"Original evaluation code not found: {base_code_path}")

    spec = importlib.util.spec_from_file_location("base_eval_module", base_code_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "ComprehensiveEvaluation"):
        raise AttributeError("The original code does not contain class 'ComprehensiveEvaluation'.")

    return module


def merge_thresholds(overrides: Dict[str, float]) -> Dict[str, float]:
    out = dict(BASELINE_THRESHOLDS)
    out.update(overrides)
    return out


def station_name_from_file(file_path: str, algorithm_key: str) -> str:
    base = os.path.basename(file_path).replace(".xlsx", "")

    patterns = {
        "ET": ["_Extra_Trees_Result", "_Extra Trees_Result", "_Result"],
        "GB": ["_Gradient_Boosting_Result", "_Gradient Boosting_Result", "_Result"],
        "RF": ["_Random_Forest_Result", "_Random Forest_Result", "_Result"],
    }

    for p in patterns.get(algorithm_key, ["_Result"]):
        if base.endswith(p):
            return base[: -len(p)]

    return base


class ThresholdAwareEvaluation:
    def __init__(self, base_module, file_path: str, station_name: str, thresholds: Dict[str, float]):
        self.thresholds = thresholds
        self._base = base_module.ComprehensiveEvaluation(file_path, station_name)

    def __getattr__(self, item):
        return getattr(self._base, item)

    def detect_peak_clipping(self, observed, physical, ml_pred):
        obs_peaks_idx = self._base.find_peaks(observed, window=5)
        obs_valleys_idx = self._base.find_valleys(observed, window=5)

        if len(obs_peaks_idx) < 3:
            return {
                'Peak_Clipping_Risk': 'Insufficient_Data',
                'Risk_Score': 0,
                'Risk_Assessment': 'Not enough peaks for reliable analysis (need >= 3 peaks)',
                'ML_Underpredict_Peaks_Pct': 0,
                'Peak_MAE_Improvement_Pct': 0,
                'Variance_Reduction_Pct': 0,
                'SDR': 1,
                'High_Values_Improvement_Pct': 0,
                'Mid_Values_Improvement_Pct': 0,
                'Low_Values_Improvement_Pct': 0,
                'Risk_Indicators': 'Insufficient data',
                'N_Peaks_Analyzed': len(obs_peaks_idx),
                'N_Valleys_Analyzed': len(obs_valleys_idx)
            }

        obs_peaks = observed[obs_peaks_idx]
        phys_peaks = physical[obs_peaks_idx]
        ml_peaks = ml_pred[obs_peaks_idx]

        phys_peak_mae = np.mean(np.abs(phys_peaks - obs_peaks))
        ml_peak_mae = np.mean(np.abs(ml_peaks - obs_peaks))
        peak_mae_improvement = ((phys_peak_mae - ml_peak_mae) / phys_peak_mae * 100) if phys_peak_mae > 0 else 0

        ml_underpredict_peaks = np.sum(ml_peaks < phys_peaks) / len(obs_peaks_idx) * 100

        phys_var = np.var(physical)
        ml_var = np.var(ml_pred)
        var_reduction = ((phys_var - ml_var) / phys_var * 100) if phys_var > 0 else 0

        obs_std = np.std(observed)
        ml_std = np.std(ml_pred)
        sdr = ml_std / obs_std if obs_std > 0 else 1

        obs_95th = np.percentile(observed, 95)
        obs_5th = np.percentile(observed, 5)

        high_idx = observed > obs_95th
        low_idx = observed < obs_5th
        mid_idx = (observed >= obs_5th) & (observed <= obs_95th)

        if np.sum(high_idx) > 10:
            phys_high_mae = np.mean(np.abs(physical[high_idx] - observed[high_idx]))
            ml_high_mae = np.mean(np.abs(ml_pred[high_idx] - observed[high_idx]))
            high_improvement = ((phys_high_mae - ml_high_mae) / phys_high_mae * 100) if phys_high_mae > 0 else 0
        else:
            high_improvement = 0

        if np.sum(low_idx) > 10:
            phys_low_mae = np.mean(np.abs(physical[low_idx] - observed[low_idx]))
            ml_low_mae = np.mean(np.abs(ml_pred[low_idx] - observed[low_idx]))
            low_improvement = ((phys_low_mae - ml_low_mae) / phys_low_mae * 100) if phys_low_mae > 0 else 0
        else:
            low_improvement = 0

        if np.sum(mid_idx) > 10:
            phys_mid_mae = np.mean(np.abs(physical[mid_idx] - observed[mid_idx]))
            ml_mid_mae = np.mean(np.abs(ml_pred[mid_idx] - observed[mid_idx]))
            mid_improvement = ((phys_mid_mae - ml_mid_mae) / phys_mid_mae * 100) if phys_mid_mae > 0 else 0
        else:
            mid_improvement = 0

        risk_indicators = []
        risk_score = 0
        has_critical_artifact = False

        if ml_underpredict_peaks > self.thresholds["peak_underpredict_pct"]:
            risk_indicators.append(
                f"ML underpredicts {ml_underpredict_peaks:.1f}% of peaks compared to Physical model"
            )
            risk_score += 3
            has_critical_artifact = True

        if (
            var_reduction > self.thresholds["variance_reduction_pct"]
            and sdr < self.thresholds["sdr_threshold"]
        ):
            risk_indicators.append(
                f"Variance reduced by {var_reduction:.1f}% and SDR={sdr:.3f}"
            )
            risk_score += 3
            has_critical_artifact = True

        if (
            peak_mae_improvement < self.thresholds["peak_improvement_pct"]
            and high_improvement < self.thresholds["extreme_improvement_pct"]
        ):
            risk_indicators.append(
                f"Minimal peak prediction improvement (<{self.thresholds['peak_improvement_pct']:.1f}%)"
            )
            risk_score += 2

        if (
            mid_improvement > self.thresholds["mid_improvement_pct"]
            and (
                high_improvement < self.thresholds["extreme_improvement_pct"]
                or low_improvement < self.thresholds["extreme_improvement_pct"]
            )
        ):
            risk_indicators.append(
                "Mid-range improved, but extreme values not improved consistently"
            )
            risk_score += 2

        if has_critical_artifact and risk_score >= 3:
            risk_level = 'HIGH'
            risk_assessment = 'High Risk: Critical mathematical artifact detected'
        elif risk_score >= 5:
            risk_level = 'HIGH'
            risk_assessment = 'High Risk: Clear mathematical artifact detected'
        elif risk_score >= 3:
            risk_level = 'MODERATE'
            risk_assessment = 'Moderate Risk: Some artifact indicators present'
        else:
            risk_level = 'LOW'
            risk_assessment = 'Low Risk: No obvious mathematical artifact'

        return {
            'Peak_Clipping_Risk': risk_level,
            'Risk_Score': risk_score,
            'Risk_Assessment': risk_assessment,
            'ML_Underpredict_Peaks_Pct': round(ml_underpredict_peaks, 2),
            'Peak_MAE_Improvement_Pct': round(peak_mae_improvement, 2),
            'Variance_Reduction_Pct': round(var_reduction, 2),
            'SDR': round(sdr, 4),
            'High_Values_Improvement_Pct': round(high_improvement, 2),
            'Mid_Values_Improvement_Pct': round(mid_improvement, 2),
            'Low_Values_Improvement_Pct': round(low_improvement, 2),
            'Risk_Indicators': '; '.join(risk_indicators) if risk_indicators else 'None',
            'N_Peaks_Analyzed': len(obs_peaks_idx),
            'N_Valleys_Analyzed': len(obs_valleys_idx)
        }

    def comprehensive_evaluation(self):
        try:
            loaded = quiet_call(self._base.load_data)
        except Exception:
            loaded = False

        if not loaded:
            return None

        try:
            observed = self._base.df['Observed'].values
            physical = self._base.df['Physical'].values
            ml_pred = self._base.df['ML_Prediction'].values

            phys_metrics = quiet_call(self._base.calculate_metrics, observed, physical, 'Physical')
            ml_metrics = quiet_call(self._base.calculate_metrics, observed, ml_pred, 'ML')

            phys_errors = physical - observed
            ml_errors = ml_pred - observed

            dm_test = quiet_call(self._base.diebold_mariano_test, phys_errors, ml_errors)
            paired_test = quiet_call(self._base.paired_tests, phys_errors, ml_errors)
            kspa_test = quiet_call(self._base.kspa_test, phys_errors, ml_errors)

            clipping_analysis = self.detect_peak_clipping(observed, physical, ml_pred)
            improvements = quiet_call(self._base.improvement_analysis, phys_metrics, ml_metrics)
            dimension_analysis = quiet_call(self._base.calculate_dimension_scores, improvements)

            conclusion = quiet_call(
                self._base.generate_conclusion,
                phys_metrics, ml_metrics, dm_test, paired_test, kspa_test,
                clipping_analysis, improvements, dimension_analysis
            )

            return {
                'physical_metrics': phys_metrics,
                'ml_metrics': ml_metrics,
                'dm_test': dm_test,
                'paired_test': paired_test,
                'kspa_test': kspa_test,
                'clipping_analysis': clipping_analysis,
                'improvements': improvements,
                'dimension_analysis': dimension_analysis,
                'conclusion': conclusion
            }

        except Exception:
            return None


def find_input_files(folder: str) -> List[str]:
    if not os.path.exists(folder):
        raise FileNotFoundError(f"Input folder not found: {folder}")
    files = sorted(glob.glob(os.path.join(folder, "*.xlsx")))
    if not files:
        raise FileNotFoundError(f"No xlsx files found in: {folder}")
    return files


def evaluate_algorithm(base_module, algorithm_key: str, folder: str, thresholds: Dict[str, float]) -> Dict[str, dict]:
    files = find_input_files(folder)
    station_results = {}

    print(f"[{algorithm_key}] files found: {len(files)}")

    for fp in files:
        station = station_name_from_file(fp, algorithm_key)
        evaluator = ThresholdAwareEvaluation(base_module, fp, station, thresholds)
        result = evaluator.comprehensive_evaluation()
        if result is not None:
            station_results[station] = result

    print(f"[{algorithm_key}] valid results: {len(station_results)}")
    return station_results


def is_pass(assessment: str) -> bool:
    return assessment in {"GENUINE_SIGNIFICANT_IMPROVEMENT", "GENUINE_MODERATE_IMPROVEMENT"}


def extract_station_table(station_results: Dict[str, dict], algorithm_key: str, scenario_name: str, thresholds: Dict[str, float]) -> pd.DataFrame:
    rows = []
    for station, result in sorted(station_results.items()):
        concl = result["conclusion"]
        clip = result["clipping_analysis"]

        rows.append({
            "Algorithm": algorithm_key,
            "Scenario": scenario_name,
            "Station": station,
            "Assessment": concl["ML_Assessment"],
            "Overall_Conclusion": concl["Overall_Conclusion"],
            "Physical_Model_Status": concl["Physical_Model_Status"],
            "Confidence_Level": concl["Confidence_Level"],
            "Dimension_Score": concl["Dimension_Score"],
            "Dimensions_Improved": concl["Dimensions_Improved"],
            "Statistical_Evidence_Count": concl["Statistical_Evidence_Count"],
            "Clipping_Risk": clip["Peak_Clipping_Risk"],
            "Risk_Score": clip["Risk_Score"],
            "ML_Underpredict_Peaks_Pct": clip["ML_Underpredict_Peaks_Pct"],
            "Peak_MAE_Improvement_Pct": clip["Peak_MAE_Improvement_Pct"],
            "Variance_Reduction_Pct": clip["Variance_Reduction_Pct"],
            "SDR": clip["SDR"],
            "High_Values_Improvement_Pct": clip["High_Values_Improvement_Pct"],
            "Mid_Values_Improvement_Pct": clip["Mid_Values_Improvement_Pct"],
            "Low_Values_Improvement_Pct": clip["Low_Values_Improvement_Pct"],
            "Peak_Underpredict_Threshold": thresholds["peak_underpredict_pct"],
            "Variance_Reduction_Threshold": thresholds["variance_reduction_pct"],
            "SDR_Threshold": thresholds["sdr_threshold"],
            "Peak_Improvement_Threshold": thresholds["peak_improvement_pct"],
            "Mid_Improvement_Threshold": thresholds["mid_improvement_pct"],
            "Extreme_Improvement_Threshold": thresholds["extreme_improvement_pct"],
        })
    return pd.DataFrame(rows)


def summarize_class_counts(df: pd.DataFrame) -> Dict[str, float]:
    out = {
        "Total_Stations": len(df),
        "Genuine_Significant": int((df["Assessment"] == "GENUINE_SIGNIFICANT_IMPROVEMENT").sum()),
        "Genuine_Moderate": int((df["Assessment"] == "GENUINE_MODERATE_IMPROVEMENT").sum()),
        "Improvement_Uncertainty": int((df["Assessment"] == "IMPROVEMENT_WITH_UNCERTAINTY").sum()),
        "Mathematical_Artifact": int((df["Assessment"] == "MATHEMATICAL_ARTIFACT").sum()),
        "No_Significant_Improvement": int((df["Assessment"] == "NO_SIGNIFICANT_IMPROVEMENT").sum()),
        "Cannot_Evaluate": int((df["Assessment"] == "CANNOT_EVALUATE").sum()),
    }

    out["Pass_Count"] = out["Genuine_Significant"] + out["Genuine_Moderate"]
    out["Pass_Rate_AllStations_Pct"] = round(out["Pass_Count"] / out["Total_Stations"] * 100, 2) if out["Total_Stations"] else np.nan

    valid_mask = df["Assessment"] != "CANNOT_EVALUATE"
    n_valid = int(valid_mask.sum())
    out["Valid_Stations"] = n_valid
    out["Pass_Rate_ValidStations_Pct"] = round(out["Pass_Count"] / n_valid * 100, 2) if n_valid else np.nan

    return out


def classify_for_agreement(df: pd.DataFrame) -> pd.Series:
    return df.set_index("Station")["Assessment"]


def jaccard_binary(a: pd.Series, b: pd.Series) -> float:
    common_idx = a.index.intersection(b.index)
    if len(common_idx) == 0:
        return np.nan
    a_bin = a.loc[common_idx].map(is_pass)
    b_bin = b.loc[common_idx].map(is_pass)
    inter = int((a_bin & b_bin).sum())
    union = int((a_bin | b_bin).sum())
    return round(inter / union, 4) if union else np.nan


def overall_agreement(a: pd.Series, b: pd.Series) -> float:
    common_idx = a.index.intersection(b.index)
    if len(common_idx) == 0:
        return np.nan
    return round(float((a.loc[common_idx] == b.loc[common_idx]).mean()), 4)


def transition_table(base_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    merged = base_df[["Station", "Assessment"]].merge(
        new_df[["Station", "Assessment"]],
        on="Station",
        how="inner",
        suffixes=("_Baseline", "_New")
    )
    return pd.crosstab(merged["Assessment_Baseline"], merged["Assessment_New"], dropna=False)


def compute_borderline_stats(baseline_df: pd.DataFrame, scenario_df: pd.DataFrame) -> Dict[str, float]:
    merged = baseline_df[["Station", "Assessment"]].merge(
        scenario_df[["Station", "Assessment"]],
        on="Station",
        how="inner",
        suffixes=("_Baseline", "_New")
    )
    if len(merged) == 0:
        return {
            "Changed_Stations_Count": np.nan,
            "Changed_Stations_Pct": np.nan,
            "Pass_to_NonPass_Count": np.nan,
            "NonPass_to_Pass_Count": np.nan,
        }

    changed = merged["Assessment_Baseline"] != merged["Assessment_New"]

    base_pass = merged["Assessment_Baseline"].map(is_pass)
    new_pass = merged["Assessment_New"].map(is_pass)

    return {
        "Changed_Stations_Count": int(changed.sum()),
        "Changed_Stations_Pct": round(float(changed.mean() * 100), 2),
        "Pass_to_NonPass_Count": int(((base_pass == True) & (new_pass == False)).sum()),
        "NonPass_to_Pass_Count": int(((base_pass == False) & (new_pass == True)).sum()),
    }


def bootstrap_pass_rate(df: pd.DataFrame, n_bootstrap: int, rng: np.random.Generator) -> pd.DataFrame:
    work = df.copy().reset_index(drop=True)
    n = len(work)
    if n == 0:
        return pd.DataFrame()

    pass_vec = work["Assessment"].map(is_pass).to_numpy(dtype=int)
    valid_vec = (work["Assessment"] != "CANNOT_EVALUATE").to_numpy(dtype=int)

    all_rates = []
    valid_rates = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        p = pass_vec[idx]
        v = valid_vec[idx]

        all_rates.append(p.mean() * 100)
        denom = v.sum()
        valid_rates.append((p.sum() / denom * 100) if denom > 0 else np.nan)

    def summarise(values: List[float], metric_name: str) -> Dict[str, float]:
        arr = np.asarray(values, dtype=float)
        return {
            "Metric": metric_name,
            "Mean_Pct": round(float(np.nanmean(arr)), 2),
            "Std_Pct": round(float(np.nanstd(arr, ddof=1)), 2),
            "CI2.5_Pct": round(float(np.nanpercentile(arr, 2.5)), 2),
            "CI50_Pct": round(float(np.nanpercentile(arr, 50)), 2),
            "CI97.5_Pct": round(float(np.nanpercentile(arr, 97.5)), 2),
        }

    return pd.DataFrame([
        summarise(all_rates, "Pass_Rate_AllStations_Pct"),
        summarise(valid_rates, "Pass_Rate_ValidStations_Pct"),
    ])


def build_joint_matrix_scenarios() -> Dict[str, Dict[str, float]]:
    scenarios = {}
    keys = list(JOINT_MATRIX_GRID.keys())
    value_lists = [JOINT_MATRIX_GRID[k] for k in keys]

    idx = 1
    for vals in itertools.product(*value_lists):
        setting = dict(zip(keys, vals))
        name = (
            f"M{idx:03d}_VR{setting['variance_reduction_pct']}"
            f"_SDR{setting['sdr_threshold']}"
            f"_PK{setting['peak_improvement_pct']}"
            f"_MID{setting['mid_improvement_pct']}"
        )
        scenarios[name] = setting
        idx += 1
    return scenarios


def run_baseline(base_module) -> Dict[str, pd.DataFrame]:
    baseline_tables = {}
    for algo, folder in INPUT_DIRS.items():
        print(f"[BASELINE] {algo}")
        results = evaluate_algorithm(base_module, algo, folder, BASELINE_THRESHOLDS)
        baseline_tables[algo] = extract_station_table(results, algo, "BASELINE", BASELINE_THRESHOLDS)
    return baseline_tables


def run_single_factor(base_module, baseline_tables: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], pd.DataFrame]]:
    summary_rows = []
    detail_tables = {}

    for factor_name, values in SINGLE_FACTOR_GRID.items():
        for value in values:
            thresholds = merge_thresholds({factor_name: float(value)})
            scenario_name = f"single_{factor_name}_{value}"

            print(f"[SINGLE] {factor_name} = {value}")

            for algo, folder in INPUT_DIRS.items():
                results = evaluate_algorithm(base_module, algo, folder, thresholds)
                df = extract_station_table(results, algo, scenario_name, thresholds)
                detail_tables[(algo, scenario_name)] = df

                base_df = baseline_tables[algo]
                base_summary = summarize_class_counts(base_df)
                row = summarize_class_counts(df)
                row.update(compute_borderline_stats(base_df, df))

                row.update({
                    "Algorithm": algo,
                    "Analysis_Type": "Single_Factor",
                    "Factor": factor_name,
                    "Factor_Value": value,
                    "Scenario": scenario_name,
                    "Agreement_Overall": overall_agreement(classify_for_agreement(base_df), classify_for_agreement(df)),
                    "Agreement_Jaccard_Pass": jaccard_binary(classify_for_agreement(base_df), classify_for_agreement(df)),
                    "Delta_PassRate_AllStations_Pct": round(row["Pass_Rate_AllStations_Pct"] - base_summary["Pass_Rate_AllStations_Pct"], 2),
                    "Delta_PassRate_ValidStations_Pct": round(row["Pass_Rate_ValidStations_Pct"] - base_summary["Pass_Rate_ValidStations_Pct"], 2),
                })
                summary_rows.append(row)

    return pd.DataFrame(summary_rows), detail_tables


def run_joint_scenarios(base_module, baseline_tables: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], pd.DataFrame], Dict[Tuple[str, str], pd.DataFrame]]:
    summary_rows = []
    detail_tables = {}
    trans_tables = {}

    for scenario_label, overrides in JOINT_SCENARIOS.items():
        thresholds = merge_thresholds(overrides)
        print(f"[JOINT-3] {scenario_label}")

        for algo, folder in INPUT_DIRS.items():
            results = evaluate_algorithm(base_module, algo, folder, thresholds)
            df = extract_station_table(results, algo, scenario_label, thresholds)
            detail_tables[(algo, scenario_label)] = df

            base_df = baseline_tables[algo]
            base_summary = summarize_class_counts(base_df)
            row = summarize_class_counts(df)
            row.update(compute_borderline_stats(base_df, df))

            row.update({
                "Algorithm": algo,
                "Analysis_Type": "Joint_Scenario_3",
                "Scenario": scenario_label,
                "Variance_Reduction_Threshold": thresholds["variance_reduction_pct"],
                "SDR_Threshold": thresholds["sdr_threshold"],
                "Peak_Improvement_Threshold": thresholds["peak_improvement_pct"],
                "Mid_Improvement_Threshold": thresholds["mid_improvement_pct"],
                "Agreement_Overall": overall_agreement(classify_for_agreement(base_df), classify_for_agreement(df)),
                "Agreement_Jaccard_Pass": jaccard_binary(classify_for_agreement(base_df), classify_for_agreement(df)),
                "Delta_PassRate_AllStations_Pct": round(row["Pass_Rate_AllStations_Pct"] - base_summary["Pass_Rate_AllStations_Pct"], 2),
                "Delta_PassRate_ValidStations_Pct": round(row["Pass_Rate_ValidStations_Pct"] - base_summary["Pass_Rate_ValidStations_Pct"], 2),
            })
            summary_rows.append(row)
            trans_tables[(algo, scenario_label)] = transition_table(base_df, df)

    return pd.DataFrame(summary_rows), detail_tables, trans_tables


def run_joint_matrix(base_module, baseline_tables: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], pd.DataFrame]]:
    summary_rows = []
    detail_tables = {}

    matrix_scenarios = build_joint_matrix_scenarios()
    total_scenarios = len(matrix_scenarios)
    print(f"[JOINT-MATRIX] total scenarios = {total_scenarios}")

    for i, (scenario_label, overrides) in enumerate(matrix_scenarios.items(), start=1):
        thresholds = merge_thresholds(overrides)
        print(f"[JOINT-MATRIX] {i}/{total_scenarios}: {scenario_label}")

        for algo, folder in INPUT_DIRS.items():
            results = evaluate_algorithm(base_module, algo, folder, thresholds)
            df = extract_station_table(results, algo, scenario_label, thresholds)
            detail_tables[(algo, scenario_label)] = df

            base_df = baseline_tables[algo]
            base_summary = summarize_class_counts(base_df)
            row = summarize_class_counts(df)
            row.update(compute_borderline_stats(base_df, df))

            row.update({
                "Algorithm": algo,
                "Analysis_Type": "Joint_Matrix",
                "Scenario": scenario_label,
                "Variance_Reduction_Threshold": thresholds["variance_reduction_pct"],
                "SDR_Threshold": thresholds["sdr_threshold"],
                "Peak_Improvement_Threshold": thresholds["peak_improvement_pct"],
                "Mid_Improvement_Threshold": thresholds["mid_improvement_pct"],
                "Agreement_Overall": overall_agreement(classify_for_agreement(base_df), classify_for_agreement(df)),
                "Agreement_Jaccard_Pass": jaccard_binary(classify_for_agreement(base_df), classify_for_agreement(df)),
                "Delta_PassRate_AllStations_Pct": round(row["Pass_Rate_AllStations_Pct"] - base_summary["Pass_Rate_AllStations_Pct"], 2),
                "Delta_PassRate_ValidStations_Pct": round(row["Pass_Rate_ValidStations_Pct"] - base_summary["Pass_Rate_ValidStations_Pct"], 2),
            })
            summary_rows.append(row)

    return pd.DataFrame(summary_rows), detail_tables


def summarise_joint_matrix_extremes(joint_matrix_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if joint_matrix_summary.empty:
        return pd.DataFrame()

    for algo, sub in joint_matrix_summary.groupby("Algorithm"):
        rows.append({
            "Algorithm": algo,
            "Min_PassRate_AllStations_Pct": round(sub["Pass_Rate_AllStations_Pct"].min(), 2),
            "Max_PassRate_AllStations_Pct": round(sub["Pass_Rate_AllStations_Pct"].max(), 2),
            "Min_Mathematical_Artifact": int(sub["Mathematical_Artifact"].min()),
            "Max_Mathematical_Artifact": int(sub["Mathematical_Artifact"].max()),
            "Min_Agreement_Overall": round(sub["Agreement_Overall"].min(), 4),
            "Max_Agreement_Overall": round(sub["Agreement_Overall"].max(), 4),
            "Min_Changed_Stations_Pct": round(sub["Changed_Stations_Pct"].min(), 2),
            "Max_Changed_Stations_Pct": round(sub["Changed_Stations_Pct"].max(), 2),
        })
    return pd.DataFrame(rows)


def run_bootstrap(baseline_tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    parts = []

    print("[BOOTSTRAP] running...")

    for algo, df in baseline_tables.items():
        out = bootstrap_pass_rate(df, N_BOOTSTRAP, rng)
        out.insert(0, "Algorithm", algo)
        out.insert(1, "Scenario", "BASELINE")
        parts.append(out)

    return pd.concat(parts, ignore_index=True)


def build_overall_summary(baseline_tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for algo, df in baseline_tables.items():
        row = summarize_class_counts(df)
        row.update({
            "Algorithm": algo,
            "Scenario": "BASELINE",
        })
        rows.append(row)
    return pd.DataFrame(rows)


def optional_compare_with_existing_summary(baseline_tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for algo, report_path in SUMMARY_REPORTS.items():
        rows.append({
            "Algorithm": algo,
            "Summary_Report_Exists": os.path.exists(report_path),
            "Summary_Report_Path": report_path,
            "Report_Dir_Exists": os.path.exists(REPORT_DIRS[algo]),
            "Report_Dir_Path": REPORT_DIRS[algo],
            "Baseline_Recomputed_Stations": len(baseline_tables[algo]),
        })
    return pd.DataFrame(rows)


def write_excel(
    baseline_tables: Dict[str, pd.DataFrame],
    baseline_summary: pd.DataFrame,
    single_summary: pd.DataFrame,
    single_detail: Dict[Tuple[str, str], pd.DataFrame],
    joint_summary: pd.DataFrame,
    joint_detail: Dict[Tuple[str, str], pd.DataFrame],
    joint_transitions: Dict[Tuple[str, str], pd.DataFrame],
    joint_matrix_summary: pd.DataFrame,
    joint_matrix_extremes: pd.DataFrame,
    bootstrap_df: pd.DataFrame,
    external_check_df: pd.DataFrame,
):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "Sensitivity_Enhanced_Results.xlsx")

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        baseline_summary.to_excel(writer, sheet_name="00_Baseline_Summary", index=False)
        bootstrap_df.to_excel(writer, sheet_name="01_Bootstrap_CI", index=False)
        single_summary.to_excel(writer, sheet_name="02_SingleFactor_Summary", index=False)
        joint_summary.to_excel(writer, sheet_name="03_JointScenario3_Summary", index=False)
        joint_matrix_summary.to_excel(writer, sheet_name="04_JointMatrix_Summary", index=False)
        joint_matrix_extremes.to_excel(writer, sheet_name="05_JointMatrix_Extremes", index=False)
        external_check_df.to_excel(writer, sheet_name="06_FileCheck", index=False)

        for algo, df in baseline_tables.items():
            df.to_excel(writer, sheet_name=f"B_{algo}", index=False)

        for (algo, scenario), df in single_detail.items():
            sheet_name = f"S_{algo}_{scenario}"[:31]
            df.to_excel(writer, sheet_name=sheet_name, index=False)

        for (algo, scenario), df in joint_detail.items():
            sheet_name = f"J_{algo}_{scenario}"[:31]
            df.to_excel(writer, sheet_name=sheet_name, index=False)

        for (algo, scenario), tab in joint_transitions.items():
            sheet_name = f"T_{algo}_{scenario}"[:31]
            tab.to_excel(writer, sheet_name=sheet_name)

    print(f"[OUTPUT] Excel saved: {out_path}")


def write_csvs(
    baseline_summary,
    single_summary,
    joint_summary,
    joint_matrix_summary,
    joint_matrix_extremes,
    bootstrap_df,
    external_check_df
):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    baseline_summary.to_csv(os.path.join(OUTPUT_DIR, "baseline_summary.csv"), index=False, encoding="utf-8-sig")
    single_summary.to_csv(os.path.join(OUTPUT_DIR, "single_factor_summary.csv"), index=False, encoding="utf-8-sig")
    joint_summary.to_csv(os.path.join(OUTPUT_DIR, "joint_scenario3_summary.csv"), index=False, encoding="utf-8-sig")
    joint_matrix_summary.to_csv(os.path.join(OUTPUT_DIR, "joint_matrix_summary.csv"), index=False, encoding="utf-8-sig")
    joint_matrix_extremes.to_csv(os.path.join(OUTPUT_DIR, "joint_matrix_extremes.csv"), index=False, encoding="utf-8-sig")
    bootstrap_df.to_csv(os.path.join(OUTPUT_DIR, "bootstrap_ci.csv"), index=False, encoding="utf-8-sig")
    external_check_df.to_csv(os.path.join(OUTPUT_DIR, "file_check.csv"), index=False, encoding="utf-8-sig")

    print(f"[OUTPUT] CSV files saved in: {OUTPUT_DIR}")


def print_path_check():
    print("=" * 70)
    print("Path check")
    print("=" * 70)
    print(f"ROOT_DIR: {ROOT_DIR}")
    print(f"BASE_CODE_PATH exists: {os.path.exists(BASE_CODE_PATH)}")
    print(f"OUTPUT_DIR: {OUTPUT_DIR}")
    print()
    print("[Input result folders]")
    for k, v in INPUT_DIRS.items():
        print(f"  {k}: exists={os.path.exists(v)}")
    print()
    print("[Report folders]")
    for k, v in REPORT_DIRS.items():
        print(f"  {k}: exists={os.path.exists(v)}")
    print()
    print("[Comprehensive reports]")
    for k, v in SUMMARY_REPORTS.items():
        print(f"  {k}: exists={os.path.exists(v)}")
    print("=" * 70)
    print()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print_path_check()

    base_module = load_base_module(BASE_CODE_PATH)

    print("[1/6] Baseline evaluation")
    baseline_tables = run_baseline(base_module)
    baseline_summary = build_overall_summary(baseline_tables)

    print("[2/6] Single-factor sensitivity")
    single_summary, single_detail = run_single_factor(base_module, baseline_tables)

    print("[3/6] Joint 3-scenario sensitivity")
    joint_summary, joint_detail, joint_transitions = run_joint_scenarios(base_module, baseline_tables)

    print("[4/6] Joint matrix sensitivity")
    joint_matrix_summary, _ = run_joint_matrix(base_module, baseline_tables)
    joint_matrix_extremes = summarise_joint_matrix_extremes(joint_matrix_summary)

    print("[5/6] Bootstrap confidence intervals")
    bootstrap_df = run_bootstrap(baseline_tables)

    print("[6/6] Writing outputs")
    external_check_df = optional_compare_with_existing_summary(baseline_tables)

    write_excel(
        baseline_tables=baseline_tables,
        baseline_summary=baseline_summary,
        single_summary=single_summary,
        single_detail=single_detail,
        joint_summary=joint_summary,
        joint_detail=joint_detail,
        joint_transitions=joint_transitions,
        joint_matrix_summary=joint_matrix_summary,
        joint_matrix_extremes=joint_matrix_extremes,
        bootstrap_df=bootstrap_df,
        external_check_df=external_check_df,
    )

    write_csvs(
        baseline_summary=baseline_summary,
        single_summary=single_summary,
        joint_summary=joint_summary,
        joint_matrix_summary=joint_matrix_summary,
        joint_matrix_extremes=joint_matrix_extremes,
        bootstrap_df=bootstrap_df,
        external_check_df=external_check_df,
    )

    print()
    print("Done.")
    print("Check first:")
    print("  00_Baseline_Summary")
    print("  02_SingleFactor_Summary")
    print("  04_JointMatrix_Summary")
    print("  05_JointMatrix_Extremes")
    print("  01_Bootstrap_CI")


if __name__ == "__main__":
    main()