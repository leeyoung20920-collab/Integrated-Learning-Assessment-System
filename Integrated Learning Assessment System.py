import pandas as pd
import numpy as np
from scipy import stats
import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter, range_boundaries
import os
import glob
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

FONT_NAME = 'Times New Roman'

THIN_BORDER = Border(
    left=Side(style='thin'),
    right=Side(style='thin'),
    top=Side(style='thin'),
    bottom=Side(style='thin')
)

MEDIUM_BORDER = Border(
    left=Side(style='medium'),
    right=Side(style='medium'),
    top=Side(style='medium'),
    bottom=Side(style='medium')
)


def apply_border_to_merged_cells(ws, cell_range, border):
    """Apply border to all cells in a merged cell range"""
    min_col, min_row, max_col, max_row = range_boundaries(cell_range)
    for row in range(min_row, max_row + 1):
        for col in range(min_col, max_col + 1):
            ws.cell(row=row, column=col).border = border


def apply_all_borders(ws):
    """Apply borders to all merged cell ranges in a worksheet"""
    for merged_range in ws.merged_cells.ranges:
        apply_border_to_merged_cells(ws, str(merged_range), THIN_BORDER)


class ComprehensiveEvaluation:
    """Comprehensive Evaluation Class with Dimension-based Assessment"""

    DIMENSION_CONFIG = {
        'efficiency': {
            'name': 'Overall Efficiency',
            'metrics': ['NSE', 'KGE', 'd', 'SS'],
            'weight': 0.25,
            'higher_better': True
        },
        'error': {
            'name': 'Error Precision',
            'metrics': ['RMSE', 'MAE', 'MedAE'],
            'weight': 0.25,
            'higher_better': False
        },
        'correlation': {
            'name': 'Correlation',
            'metrics': ['R2'],
            'weight': 0.15,
            'higher_better': True
        },
        'bias': {
            'name': 'Systematic Bias',
            'metrics': ['PBIAS'],
            'weight': 0.10,
            'higher_better': False,
            'absolute': True
        },
        'extreme': {
            'name': 'Extreme Values',
            'metrics': ['P95AE'],
            'weight': 0.15,
            'higher_better': False
        },
        'relative_error': {
            'name': 'Relative Error',
            'metrics': ['MAPE', 'sMAPE'],
            'weight': 0.10,
            'higher_better': False
        }
    }

    CORE_METRICS = ['NSE', 'KGE', 'd', 'SS', 'RMSE', 'MAE', 'MedAE',
                   'R2', 'PBIAS', 'P95AE', 'MAPE', 'sMAPE']

    def __init__(self, file_path, station_name):
        """Initialize"""
        self.file_path = file_path
        self.station_name = station_name
        self.df = None
        self.results = {}

    def load_data(self):
        """Load data"""
        try:
            self.df = pd.read_excel(self.file_path)
            print(f"[OK] Successfully loaded {self.station_name}: {len(self.df)} records")
            return True
        except Exception as e:
            print(f"[FAIL] Failed to load {self.station_name}: {str(e)}")
            return False

    def calculate_metrics(self, observed, predicted, model_name):
        """Calculate core performance metrics (10 essential metrics only)"""

        n = len(observed)
        obs_mean = np.mean(observed)
        obs_std = np.std(observed, ddof=1)
        pred_mean = np.mean(predicted)
        pred_std = np.std(predicted, ddof=1)

        errors = predicted - observed
        abs_errors = np.abs(errors)
        squared_errors = errors ** 2

        nse = 1 - (np.sum(squared_errors) / np.sum((observed - obs_mean) ** 2))
        rmse = np.sqrt(np.mean(squared_errors))
        mae = np.mean(abs_errors)
        mape = np.mean(np.abs(errors / (observed + 1e-10))) * 100

        correlation = np.corrcoef(observed, predicted)[0, 1]
        r_squared = correlation ** 2

        std_ratio = pred_std / obs_std

        numerator = np.sum(squared_errors)
        denominator = np.sum((np.abs(predicted - obs_mean) + np.abs(observed - obs_mean)) ** 2)
        if denominator > 0:
            index_of_agreement = 1 - (numerator / denominator)
        else:
            index_of_agreement = np.nan

        kge = 1 - np.sqrt((correlation - 1)**2 + (std_ratio - 1)**2 + (pred_mean/obs_mean - 1)**2)
        smape = np.mean(2 * abs_errors / (np.abs(observed) + np.abs(predicted) + 1e-10)) * 100
        skill_score = 1 - (rmse / obs_std)
        medae = np.median(abs_errors)
        p95_ae = np.percentile(abs_errors, 95)
        pbias = (np.sum(errors) / np.sum(observed)) * 100

        metrics = {
            'Model': model_name,
            'N_Samples': n,
            'NSE': round(nse, 4),
            'RMSE': round(rmse, 4),
            'MAE': round(mae, 4),
            'MedAE': round(medae, 4),
            'MAPE': round(mape, 2),
            'sMAPE': round(smape, 2),
            'R2': round(r_squared, 4),
            'PBIAS': round(pbias, 2),
            'd': round(index_of_agreement, 4),
            'KGE': round(kge, 4),
            'SS': round(skill_score, 4),
            'P95AE': round(p95_ae, 4),
            'Obs_Mean': round(obs_mean, 4),
            'Obs_Std': round(obs_std, 4),
            'Pred_Mean': round(pred_mean, 4),
            'Pred_Std': round(pred_std, 4),
            'Std_Ratio': round(std_ratio, 4)
        }

        return metrics

    def diebold_mariano_test(self, errors1, errors2):
        """Diebold-Mariano Test for comparing predictive accuracy"""

        loss_diff = errors1**2 - errors2**2
        mean_diff = np.mean(loss_diff)

        n = len(loss_diff)
        max_lag = int(np.floor(4 * (n/100)**(2/9)))

        gamma_0 = np.var(loss_diff, ddof=1)
        gamma_sum = 0

        for lag in range(1, min(max_lag + 1, n//2)):
            if len(loss_diff) > lag:
                gamma_lag = np.cov(loss_diff[:-lag], loss_diff[lag:])[0, 1]
                gamma_sum += (1 - lag/(max_lag + 1)) * gamma_lag

        variance = gamma_0 + 2 * gamma_sum
        se = np.sqrt(variance / n)

        if se > 0:
            dm_stat = mean_diff / se
            p_value = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))
        else:
            dm_stat = 0
            p_value = 1.0

        return {
            'DM_Statistic': round(dm_stat, 4),
            'DM_P_Value': round(p_value, 4),
            'DM_Significant': 'Yes' if p_value < 0.05 else 'No',
            'DM_Better_Model': 'ML' if dm_stat > 0 and p_value < 0.05 else ('Physical' if dm_stat < 0 and p_value < 0.05 else 'No_Significant_Difference')
        }

    def paired_tests(self, errors1, errors2):
        """Paired Tests (t-test and Wilcoxon test)"""

        abs_errors1 = np.abs(errors1)
        abs_errors2 = np.abs(errors2)

        try:
            t_stat, t_pvalue = stats.ttest_rel(abs_errors1, abs_errors2)
        except:
            t_stat, t_pvalue = 0, 1.0

        try:
            w_stat, w_pvalue = stats.wilcoxon(abs_errors1, abs_errors2)
        except:
            w_stat, w_pvalue = 0, 1.0

        return {
            'Paired_t_Statistic': round(t_stat, 4),
            'Paired_t_P_Value': round(t_pvalue, 4),
            'Paired_t_Significant': 'Yes' if t_pvalue < 0.05 else 'No',
            'Wilcoxon_Statistic': round(w_stat, 4),
            'Wilcoxon_P_Value': round(w_pvalue, 4),
            'Wilcoxon_Significant': 'Yes' if w_pvalue < 0.05 else 'No'
        }

    def kspa_test(self, phys_errors, ml_errors):
        """
        Kolmogorov-Smirnov Predictive Accuracy (KSPA) Test

        Reference:
        Hassani, H., & Silva, E. S. (2015). A Kolmogorov-Smirnov based test for
        comparing the predictive accuracy of two sets of forecasts.
        Econometrics, 3(3), 590-609. https://doi.org/10.3390/econometrics3030590
        """

        abs_phys_errors = np.abs(phys_errors)
        abs_ml_errors = np.abs(ml_errors)

        try:
            ks_stat, ks_p = stats.ks_2samp(abs_phys_errors, abs_ml_errors)

            phys_mean_error = np.mean(abs_phys_errors)
            ml_mean_error = np.mean(abs_ml_errors)
            phys_median_error = np.median(abs_phys_errors)
            ml_median_error = np.median(abs_ml_errors)

            ml_has_lower_errors = (ml_mean_error < phys_mean_error) and (ml_median_error < phys_median_error)
            phys_has_lower_errors = (phys_mean_error < ml_mean_error) and (phys_median_error < ml_median_error)

            if ks_p < 0.05:
                if ml_has_lower_errors:
                    better_model = 'ML'
                elif phys_has_lower_errors:
                    better_model = 'Physical'
                else:
                    better_model = 'ML' if ml_mean_error < phys_mean_error else 'Physical'
            else:
                better_model = 'No_Significant_Difference'

        except Exception as e:
            ks_stat, ks_p = 0, 1.0
            better_model = 'No_Significant_Difference'

        return {
            'KSPA_Statistic': round(ks_stat, 4),
            'KSPA_P_Value': round(ks_p, 4),
            'KSPA_Significant': 'Yes' if ks_p < 0.05 else 'No',
            'KSPA_Better_Model': better_model,
            'Physical_Mean_AbsError': round(np.mean(abs_phys_errors), 4),
            'ML_Mean_AbsError': round(np.mean(abs_ml_errors), 4),
            'Physical_Median_AbsError': round(np.median(abs_phys_errors), 4),
            'ML_Median_AbsError': round(np.median(abs_ml_errors), 4)
        }

    def find_peaks(self, data, window=5):
        """Find peak points"""
        peaks = []
        for i in range(window, len(data) - window):
            if data[i] == max(data[i-window:i+window+1]):
                peaks.append(i)
        return np.array(peaks)

    def find_valleys(self, data, window=5):
        """Find valley points"""
        valleys = []
        for i in range(window, len(data) - window):
            if data[i] == min(data[i-window:i+window+1]):
                valleys.append(i)
        return np.array(valleys)

    def detect_peak_clipping(self, observed, physical, ml_pred):
        """Detect Peak Clipping Phenomenon (Mathematical Artifact Detection)"""

        obs_peaks_idx = self.find_peaks(observed, window=5)
        obs_valleys_idx = self.find_valleys(observed, window=5)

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

        if ml_underpredict_peaks > 70:
            risk_indicators.append(f"ML underpredicts {ml_underpredict_peaks:.1f}% of peaks compared to Physical model")
            risk_score += 3
            has_critical_artifact = True

        if var_reduction > 25 and sdr < 0.75:
            risk_indicators.append(f"Variance reduced by {var_reduction:.1f}% and deviates from observed variance")
            risk_score += 3
            has_critical_artifact = True

        if peak_mae_improvement < 5 and high_improvement < 5:
            risk_indicators.append("Minimal peak prediction improvement (<5%)")
            risk_score += 2

        if mid_improvement > 15 and (high_improvement < 5 or low_improvement < 5):
            risk_indicators.append("Only mid-range values improved significantly, extreme values not improved")
            risk_score += 2

        if has_critical_artifact and risk_score >= 3:
            risk_level = 'HIGH'
            risk_assessment = 'High Risk: Critical mathematical artifact detected (peak clipping or over-smoothing)'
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

    def improvement_analysis(self, phys_metrics, ml_metrics):
        """Improvement analysis for 10 core metrics only"""

        improvements = {}

        metrics_higher_better = ['NSE', 'R2', 'd', 'KGE', 'SS']
        metrics_lower_better = ['RMSE', 'MAE', 'MedAE', 'MAPE', 'sMAPE', 'P95AE']
        metrics_closer_zero = ['PBIAS']

        for metric in metrics_higher_better:
            if metric in phys_metrics and metric in ml_metrics:
                phys_val = phys_metrics[metric]
                ml_val = ml_metrics[metric]
                if abs(phys_val) > 1e-10:
                    improvement = ((ml_val - phys_val) / abs(phys_val)) * 100
                else:
                    improvement = 0
                improvements[f'{metric}_Improvement_Pct'] = round(improvement, 2)

        for metric in metrics_lower_better:
            if metric in phys_metrics and metric in ml_metrics:
                phys_val = phys_metrics[metric]
                ml_val = ml_metrics[metric]
                if abs(phys_val) > 1e-10:
                    improvement = ((phys_val - ml_val) / abs(phys_val)) * 100
                else:
                    improvement = 0
                improvements[f'{metric}_Improvement_Pct'] = round(improvement, 2)

        for metric in metrics_closer_zero:
            if metric in phys_metrics and metric in ml_metrics:
                phys_val = phys_metrics[metric]
                ml_val = ml_metrics[metric]
                if abs(phys_val) > 1e-10:
                    improvement = ((abs(phys_val) - abs(ml_val)) / abs(phys_val)) * 100
                    if abs(phys_val) < 5:
                        abs_diff = abs(phys_val) - abs(ml_val)
                        improvement = abs_diff * 10
                        improvement = max(-100, min(100, improvement))
                else:
                    improvement = 0
                improvements[f'{metric}_Improvement_Pct'] = round(improvement, 2)

        return improvements

    def calculate_dimension_scores(self, improvements):
        """Calculate dimension-based scores from 10 core metrics"""

        dimension_scores = {}

        for dim_key, dim_config in self.DIMENSION_CONFIG.items():
            metric_improvements = []

            for metric in dim_config['metrics']:
                imp_key = f'{metric}_Improvement_Pct'
                if imp_key in improvements:
                    metric_improvements.append(improvements[imp_key])

            if metric_improvements:
                dim_score = np.mean(metric_improvements)
                dimension_scores[dim_key] = {
                    'name': dim_config['name'],
                    'score': round(dim_score, 2),
                    'weight': dim_config['weight'],
                    'metrics_used': dim_config['metrics'],
                    'weighted_contribution': round(dim_score * dim_config['weight'], 2)
                }
            else:
                dimension_scores[dim_key] = {
                    'name': dim_config['name'],
                    'score': 0,
                    'weight': dim_config['weight'],
                    'metrics_used': dim_config['metrics'],
                    'weighted_contribution': 0
                }

        total_weighted_score = sum(d['weighted_contribution'] for d in dimension_scores.values())
        dimensions_improved = sum(1 for d in dimension_scores.values() if d['score'] > 10)
        dimensions_moderate = sum(1 for d in dimension_scores.values() if 5 < d['score'] <= 10)

        return {
            'dimension_scores': dimension_scores,
            'total_weighted_score': round(total_weighted_score, 2),
            'dimensions_significantly_improved': dimensions_improved,
            'dimensions_moderately_improved': dimensions_moderate
        }

    def comprehensive_evaluation(self):
        """Execute comprehensive evaluation"""

        if not self.load_data():
            return None

        try:
            observed = self.df['Observed'].values
            physical = self.df['Physical'].values
            ml_pred = self.df['ML_Prediction'].values

            print(f"  |- Evaluating Physical model performance...")
            phys_metrics = self.calculate_metrics(observed, physical, 'Physical')

            print(f"  |- Evaluating ML model performance...")
            ml_metrics = self.calculate_metrics(observed, ml_pred, 'ML')

            print(f"  |- Performing statistical tests (including KSPA)...")
            phys_errors = physical - observed
            ml_errors = ml_pred - observed

            dm_test = self.diebold_mariano_test(phys_errors, ml_errors)
            paired_test = self.paired_tests(phys_errors, ml_errors)
            kspa_test = self.kspa_test(phys_errors, ml_errors)

            print(f"  |- Detecting mathematical artifacts...")
            clipping_analysis = self.detect_peak_clipping(observed, physical, ml_pred)

            print(f"  |- Analyzing improvements across 10 core metrics...")
            improvements = self.improvement_analysis(phys_metrics, ml_metrics)

            print(f"  |- Calculating dimension-based scores...")
            dimension_analysis = self.calculate_dimension_scores(improvements)

            print(f"  |- Generating comprehensive conclusion...")
            conclusion = self.generate_conclusion(
                phys_metrics, ml_metrics, dm_test,
                paired_test, kspa_test, clipping_analysis,
                improvements, dimension_analysis
            )

            self.results = {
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

            return self.results

        except Exception as e:
            print(f"  [FAIL] Evaluation failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def generate_conclusion(self, phys_metrics, ml_metrics, dm_test,
                           paired_test, kspa_test, clipping_analysis,
                           improvements, dimension_analysis):
        """Generate comprehensive conclusion"""

        phys_nse = phys_metrics['NSE']
        phys_r2 = phys_metrics['R2']

        phys_valid_strict = phys_nse > 0.65 and phys_r2 > 0.7
        phys_valid_moderate = phys_nse > 0.5 and phys_r2 > 0.6
        phys_valid_weak = phys_nse > 0.3 and phys_r2 > 0.5

        if not phys_valid_weak:
            return {
                'Physical_Model_Status': 'INVALID',
                'Physical_NSE': phys_nse,
                'Physical_R2': phys_r2,
                'ML_Assessment': 'CANNOT_EVALUATE',
                'Overall_Conclusion': 'UNRELIABLE',
                'Explanation': f'Physical model performance insufficient (NSE={phys_nse:.3f}, R2={phys_r2:.3f})',
                'Recommendation': 'First improve physical model to NSE>0.5 and R2>0.6',
                'Confidence_Level': 'N/A',
                'Dimension_Score': 0,
                'Dimensions_Improved': 0,
                'Statistical_Evidence_Count': '0/4',
                'DM_Test_Significant': 'N/A',
                'Paired_t_Significant': 'N/A',
                'Wilcoxon_Significant': 'N/A',
                'KSPA_Test_Result': 'N/A',
                'Clipping_Risk': 'N/A',
                'Risk_Score': 0,
                'Key_Improvements': 'N/A'
            }

        if phys_valid_strict:
            phys_quality = 'GOOD'
        elif phys_valid_moderate:
            phys_quality = 'ACCEPTABLE'
        else:
            phys_quality = 'WEAK'

        total_score = dimension_analysis['total_weighted_score']
        dims_improved = dimension_analysis['dimensions_significantly_improved']
        dims_moderate = dimension_analysis['dimensions_moderately_improved']

        dm_significant = dm_test['DM_Significant'] == 'Yes' and dm_test['DM_Better_Model'] == 'ML'
        t_significant = paired_test['Paired_t_Significant'] == 'Yes'
        wilcoxon_significant = paired_test['Wilcoxon_Significant'] == 'Yes'
        kspa_significant = kspa_test['KSPA_Significant'] == 'Yes' and kspa_test['KSPA_Better_Model'] == 'ML'

        statistical_evidence = sum([dm_significant, t_significant, wilcoxon_significant, kspa_significant])

        clipping_risk = clipping_analysis['Peak_Clipping_Risk']
        risk_score = clipping_analysis['Risk_Score']
        has_high_risk = clipping_risk == 'HIGH'
        has_moderate_risk = clipping_risk == 'MODERATE'

        improvement_details = []
        for dim_key, dim_data in dimension_analysis['dimension_scores'].items():
            if dim_data['score'] > 5:
                improvement_details.append(f"{dim_data['name']}: {dim_data['score']:.1f}%")

        if ((dims_improved >= 4 or total_score > 30) and
            statistical_evidence >= 4 and
            clipping_risk == 'LOW'):
            assessment = 'GENUINE_SIGNIFICANT_IMPROVEMENT'
            conclusion = 'Genuine Significant Improvement'
            explanation = (f"ML model demonstrates genuine improvement. "
                          f"Weighted score: {total_score:.1f}%, {dims_improved}/6 dimensions >10%. "
                          f"All 4/4 statistical tests significant, risk score={risk_score}.")
            recommendation = 'Strongly Recommended for operational forecasting.'
            confidence = 'HIGH'

        elif ((dims_improved >= 3 or total_score > 20) and
              statistical_evidence >= 3 and
              not has_high_risk):
            assessment = 'GENUINE_MODERATE_IMPROVEMENT'
            conclusion = 'Genuine Moderate Improvement'
            explanation = (f"ML model shows credible improvement. Score: {total_score:.1f}%, "
                          f"{dims_improved}/6 dimensions >10%. "
                          f"Statistical tests: {statistical_evidence}/4 significant.")
            recommendation = 'Recommended with monitoring of extreme values.'
            confidence = 'MODERATE'

        elif ((dims_improved >= 2 or total_score > 10) and
              not has_high_risk):
            assessment = 'IMPROVEMENT_WITH_UNCERTAINTY'
            conclusion = 'Improvement with Uncertainty'
            explanation = (f"ML model shows partial improvement. Score: {total_score:.1f}%, "
                          f"{dims_improved}/6 dimensions >10%. "
                          f"Statistical significance limited ({statistical_evidence}/4).")
            recommendation = 'Use with Caution: Consider additional validation.'
            confidence = 'LOW'

        elif has_high_risk:
            assessment = 'MATHEMATICAL_ARTIFACT'
            conclusion = 'Mathematical Artifact'
            explanation = (f"High-risk artifact detected (risk score={risk_score}). "
                          f"Improvement may be due to peak clipping.")
            recommendation = 'Not Recommended: Redesign model to avoid artifacts.'
            confidence = 'HIGH'

        else:
            assessment = 'NO_SIGNIFICANT_IMPROVEMENT'
            conclusion = 'No Significant Improvement'
            explanation = (f"ML model does not demonstrate significant improvement. "
                          f"Score: {total_score:.1f}%, {dims_improved}/6 dimensions >10%.")
            recommendation = 'Not Recommended: Consider other algorithms.'
            confidence = 'MODERATE'

        return {
            'Physical_Model_Status': phys_quality,
            'Physical_NSE': round(phys_nse, 4),
            'Physical_R2': round(phys_r2, 4),
            'ML_Assessment': assessment,
            'Overall_Conclusion': conclusion,
            'Dimension_Score': total_score,
            'Dimensions_Improved': dims_improved,
            'Dimensions_Moderate': dims_moderate,
            'Statistical_Evidence_Count': f"{statistical_evidence}/4",
            'DM_Test_Significant': 'Yes' if dm_significant else 'No',
            'Paired_t_Significant': paired_test['Paired_t_Significant'],
            'Wilcoxon_Significant': paired_test['Wilcoxon_Significant'],
            'KSPA_Test_Result': kspa_test['KSPA_Better_Model'],
            'Clipping_Risk': clipping_risk,
            'Risk_Score': risk_score,
            'Explanation': explanation,
            'Key_Improvements': '; '.join(improvement_details) if improvement_details else 'Minimal',
            'Recommendation': recommendation,
            'Confidence_Level': confidence
        }


def create_station_report(station_name, results, output_path):
    """Create detailed report for a single station with improved formatting"""

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Detailed Analysis"

    title_font = Font(name=FONT_NAME, size=14, bold=True)
    header_font = Font(name=FONT_NAME, size=11, bold=True, color='FFFFFF')
    normal_font = Font(name=FONT_NAME, size=11)
    bold_font = Font(name=FONT_NAME, size=11, bold=True)

    header_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
    conclusion_fill = PatternFill(start_color='FFC000', end_color='FFC000', fill_type='solid')
    good_fill = PatternFill(start_color='C6EFCE', end_color='C6EFCE', fill_type='solid')
    warning_fill = PatternFill(start_color='FFEB9C', end_color='FFEB9C', fill_type='solid')
    bad_fill = PatternFill(start_color='FFC7CE', end_color='FFC7CE', fill_type='solid')
    dim_fill = PatternFill(start_color='E2EFDA', end_color='E2EFDA', fill_type='solid')

    center_align = Alignment(horizontal='center', vertical='center', wrap_text=True)
    left_align = Alignment(horizontal='left', vertical='center', wrap_text=True)

    ws['A1'] = f'Station: {station_name} - Comprehensive Evaluation Report (v3.0)'
    ws['A1'].font = title_font
    ws.merge_cells('A1:D1')
    ws['A1'].alignment = center_align
    ws['A1'].border = THIN_BORDER

    current_row = 3

    ws[f'A{current_row}'] = 'COMPREHENSIVE CONCLUSION'
    ws[f'A{current_row}'].font = bold_font
    ws[f'A{current_row}'].fill = conclusion_fill
    ws.merge_cells(f'A{current_row}:D{current_row}')
    ws[f'A{current_row}'].alignment = center_align
    ws[f'A{current_row}'].border = THIN_BORDER
    current_row += 1

    concl = results['conclusion']
    conclusion_items = [
        ('Overall Assessment', concl['ML_Assessment']),
        ('Conclusion', concl['Overall_Conclusion']),
        ('Physical Model Status', concl['Physical_Model_Status']),
        ('Clipping Risk', concl['Clipping_Risk']),
        ('Risk Score', concl['Risk_Score']),
        ('Confidence Level', concl['Confidence_Level']),
        ('Statistical Evidence', concl['Statistical_Evidence_Count']),
        ('Dimension Score', f"{concl['Dimension_Score']}%"),
        ('Dimensions Improved (>10%)', f"{concl['Dimensions_Improved']}/6"),
        ('Explanation', concl['Explanation']),
        ('Key Improvements', concl['Key_Improvements']),
        ('Recommendation', concl['Recommendation'])
    ]

    for item_name, item_value in conclusion_items:
        ws[f'A{current_row}'] = item_name
        ws[f'A{current_row}'].font = bold_font
        ws[f'A{current_row}'].border = THIN_BORDER
        ws[f'B{current_row}'] = str(item_value)
        ws[f'B{current_row}'].font = normal_font
        ws[f'B{current_row}'].alignment = left_align
        ws[f'B{current_row}'].border = THIN_BORDER
        ws[f'C{current_row}'].border = THIN_BORDER
        ws[f'D{current_row}'].border = THIN_BORDER
        ws.merge_cells(f'B{current_row}:D{current_row}')
        current_row += 1

    current_row += 1

    ws[f'A{current_row}'] = 'DIMENSION-BASED ASSESSMENT (10 Core Metrics)'
    ws[f'A{current_row}'].font = bold_font
    ws[f'A{current_row}'].fill = dim_fill
    ws.merge_cells(f'A{current_row}:D{current_row}')
    ws[f'A{current_row}'].alignment = center_align
    ws[f'A{current_row}'].border = THIN_BORDER
    current_row += 1

    dim_headers = ['Dimension', 'Score (%)', 'Weight', 'Contribution']
    for col, header in enumerate(dim_headers, 1):
        cell = ws.cell(current_row, col)
        cell.value = header
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align
        cell.border = THIN_BORDER
    current_row += 1

    dim_analysis = results['dimension_analysis']['dimension_scores']
    for dim_key, dim_data in dim_analysis.items():
        ws.cell(current_row, 1).value = dim_data['name']
        ws.cell(current_row, 1).font = normal_font
        ws.cell(current_row, 1).border = THIN_BORDER

        ws.cell(current_row, 2).value = dim_data['score']
        ws.cell(current_row, 2).font = normal_font
        ws.cell(current_row, 2).alignment = center_align
        ws.cell(current_row, 2).border = THIN_BORDER
        if dim_data['score'] > 10:
            ws.cell(current_row, 2).fill = good_fill
        elif dim_data['score'] > 5:
            ws.cell(current_row, 2).fill = warning_fill

        ws.cell(current_row, 3).value = f"{dim_data['weight']*100:.0f}%"
        ws.cell(current_row, 3).font = normal_font
        ws.cell(current_row, 3).alignment = center_align
        ws.cell(current_row, 3).border = THIN_BORDER

        ws.cell(current_row, 4).value = dim_data['weighted_contribution']
        ws.cell(current_row, 4).font = normal_font
        ws.cell(current_row, 4).alignment = center_align
        ws.cell(current_row, 4).border = THIN_BORDER
        current_row += 1

    ws.cell(current_row, 1).value = 'TOTAL WEIGHTED SCORE'
    ws.cell(current_row, 1).font = bold_font
    ws.cell(current_row, 1).border = THIN_BORDER
    ws.cell(current_row, 2).border = THIN_BORDER
    ws.cell(current_row, 3).border = THIN_BORDER
    ws.merge_cells(f'A{current_row}:C{current_row}')
    ws.cell(current_row, 4).value = results['dimension_analysis']['total_weighted_score']
    ws.cell(current_row, 4).font = bold_font
    ws.cell(current_row, 4).alignment = center_align
    ws.cell(current_row, 4).border = THIN_BORDER
    ws.cell(current_row, 4).fill = good_fill if results['dimension_analysis']['total_weighted_score'] > 20 else warning_fill
    current_row += 2

    ws[f'A{current_row}'] = '10 CORE PERFORMANCE METRICS COMPARISON'
    ws[f'A{current_row}'].font = bold_font
    ws[f'A{current_row}'].fill = header_fill
    ws.merge_cells(f'A{current_row}:D{current_row}')
    ws[f'A{current_row}'].alignment = center_align
    ws[f'A{current_row}'].border = THIN_BORDER
    current_row += 1

    metric_headers = ['Metric', 'Physical', 'ML', 'Improvement(%)']
    for col, header in enumerate(metric_headers, 1):
        cell = ws.cell(current_row, col)
        cell.value = header
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align
        cell.border = THIN_BORDER
    current_row += 1

    metrics_list = ['NSE', 'RMSE', 'MAE', 'MedAE', 'MAPE', 'sMAPE',
                   'R2', 'PBIAS', 'd', 'KGE', 'SS', 'P95AE']

    phys_metrics = results['physical_metrics']
    ml_metrics = results['ml_metrics']
    improvements = results['improvements']

    for metric in metrics_list:
        ws.cell(current_row, 1).value = metric
        ws.cell(current_row, 1).font = normal_font
        ws.cell(current_row, 1).border = THIN_BORDER

        ws.cell(current_row, 2).value = phys_metrics.get(metric, 'N/A')
        ws.cell(current_row, 2).font = normal_font
        ws.cell(current_row, 2).alignment = center_align
        ws.cell(current_row, 2).border = THIN_BORDER

        ws.cell(current_row, 3).value = ml_metrics.get(metric, 'N/A')
        ws.cell(current_row, 3).font = normal_font
        ws.cell(current_row, 3).alignment = center_align
        ws.cell(current_row, 3).border = THIN_BORDER

        imp_key = f'{metric}_Improvement_Pct'
        imp_value = improvements.get(imp_key, 0)
        ws.cell(current_row, 4).value = imp_value
        ws.cell(current_row, 4).font = normal_font
        ws.cell(current_row, 4).alignment = center_align
        ws.cell(current_row, 4).border = THIN_BORDER

        if imp_value > 10:
            ws.cell(current_row, 4).fill = good_fill
        elif imp_value > 0:
            ws.cell(current_row, 4).fill = warning_fill
        elif imp_value < 0:
            ws.cell(current_row, 4).fill = bad_fill

        current_row += 1

    current_row += 1

    ws[f'A{current_row}'] = 'STATISTICAL TESTS RESULTS (4 Tests)'
    ws[f'A{current_row}'].font = bold_font
    ws[f'A{current_row}'].fill = header_fill
    ws.merge_cells(f'A{current_row}:D{current_row}')
    ws[f'A{current_row}'].alignment = center_align
    ws[f'A{current_row}'].border = THIN_BORDER
    current_row += 1

    ws[f'A{current_row}'] = '1. Diebold-Mariano Test'
    ws[f'A{current_row}'].font = bold_font
    ws.merge_cells(f'A{current_row}:D{current_row}')
    ws[f'A{current_row}'].border = THIN_BORDER
    current_row += 1

    dm_items = [
        ('DM Statistic', results['dm_test']['DM_Statistic']),
        ('DM P-Value', results['dm_test']['DM_P_Value']),
        ('Significant (p<0.05)', results['dm_test']['DM_Significant']),
        ('Better Model', results['dm_test']['DM_Better_Model'])
    ]
    for item_name, item_value in dm_items:
        ws[f'A{current_row}'] = item_name
        ws[f'A{current_row}'].font = normal_font
        ws[f'A{current_row}'].border = THIN_BORDER
        ws[f'B{current_row}'] = str(item_value)
        ws[f'B{current_row}'].font = normal_font
        ws[f'B{current_row}'].border = THIN_BORDER
        ws[f'C{current_row}'].border = THIN_BORDER
        ws[f'D{current_row}'].border = THIN_BORDER
        current_row += 1

    ws[f'A{current_row}'] = '2. Paired t-Test'
    ws[f'A{current_row}'].font = bold_font
    ws.merge_cells(f'A{current_row}:D{current_row}')
    ws[f'A{current_row}'].border = THIN_BORDER
    current_row += 1

    t_items = [
        ('t-Statistic', results['paired_test']['Paired_t_Statistic']),
        ('P-Value', results['paired_test']['Paired_t_P_Value']),
        ('Significant (p<0.05)', results['paired_test']['Paired_t_Significant'])
    ]
    for item_name, item_value in t_items:
        ws[f'A{current_row}'] = item_name
        ws[f'A{current_row}'].font = normal_font
        ws[f'A{current_row}'].border = THIN_BORDER
        ws[f'B{current_row}'] = str(item_value)
        ws[f'B{current_row}'].font = normal_font
        ws[f'B{current_row}'].border = THIN_BORDER
        ws[f'C{current_row}'].border = THIN_BORDER
        ws[f'D{current_row}'].border = THIN_BORDER
        current_row += 1

    ws[f'A{current_row}'] = '3. Wilcoxon Signed-Rank Test'
    ws[f'A{current_row}'].font = bold_font
    ws.merge_cells(f'A{current_row}:D{current_row}')
    ws[f'A{current_row}'].border = THIN_BORDER
    current_row += 1

    w_items = [
        ('Wilcoxon Statistic', results['paired_test']['Wilcoxon_Statistic']),
        ('P-Value', results['paired_test']['Wilcoxon_P_Value']),
        ('Significant (p<0.05)', results['paired_test']['Wilcoxon_Significant'])
    ]
    for item_name, item_value in w_items:
        ws[f'A{current_row}'] = item_name
        ws[f'A{current_row}'].font = normal_font
        ws[f'A{current_row}'].border = THIN_BORDER
        ws[f'B{current_row}'] = str(item_value)
        ws[f'B{current_row}'].font = normal_font
        ws[f'B{current_row}'].border = THIN_BORDER
        ws[f'C{current_row}'].border = THIN_BORDER
        ws[f'D{current_row}'].border = THIN_BORDER
        current_row += 1

    ws[f'A{current_row}'] = '4. KSPA Test (Kolmogorov-Smirnov Predictive Accuracy)'
    ws[f'A{current_row}'].font = bold_font
    ws.merge_cells(f'A{current_row}:D{current_row}')
    ws[f'A{current_row}'].border = THIN_BORDER
    current_row += 1

    kspa_items = [
        ('KSPA Statistic', results['kspa_test']['KSPA_Statistic']),
        ('P-Value', results['kspa_test']['KSPA_P_Value']),
        ('Significant (p<0.05)', results['kspa_test']['KSPA_Significant']),
        ('Better Model', results['kspa_test']['KSPA_Better_Model']),
        ('Physical Mean Abs Error', results['kspa_test']['Physical_Mean_AbsError']),
        ('ML Mean Abs Error', results['kspa_test']['ML_Mean_AbsError'])
    ]
    for item_name, item_value in kspa_items:
        ws[f'A{current_row}'] = item_name
        ws[f'A{current_row}'].font = normal_font
        ws[f'A{current_row}'].border = THIN_BORDER
        ws[f'B{current_row}'] = str(item_value)
        ws[f'B{current_row}'].font = normal_font
        ws[f'B{current_row}'].border = THIN_BORDER
        ws[f'C{current_row}'].border = THIN_BORDER
        ws[f'D{current_row}'].border = THIN_BORDER
        current_row += 1

    current_row += 1

    ws[f'A{current_row}'] = 'MATHEMATICAL ARTIFACT DETECTION'
    ws[f'A{current_row}'].font = bold_font
    ws[f'A{current_row}'].fill = header_fill
    ws.merge_cells(f'A{current_row}:D{current_row}')
    ws[f'A{current_row}'].alignment = center_align
    ws[f'A{current_row}'].border = THIN_BORDER
    current_row += 1

    clip = results['clipping_analysis']
    clip_items = [
        ('Peak Clipping Risk', clip['Peak_Clipping_Risk']),
        ('Risk Score', clip['Risk_Score']),
        ('Risk Assessment', clip['Risk_Assessment']),
        ('Risk Indicators', clip.get('Risk_Indicators', 'None')),
        ('ML Underpredict Peaks (%)', clip['ML_Underpredict_Peaks_Pct']),
        ('Peak MAE Improvement (%)', clip['Peak_MAE_Improvement_Pct']),
        ('Variance Reduction (%)', clip['Variance_Reduction_Pct']),
        ('SDR (ML/Obs Std Ratio)', clip['SDR']),
        ('High Values Improvement (%)', clip['High_Values_Improvement_Pct']),
        ('Mid Values Improvement (%)', clip['Mid_Values_Improvement_Pct']),
        ('Low Values Improvement (%)', clip['Low_Values_Improvement_Pct']),
        ('Number of Peaks Analyzed', clip['N_Peaks_Analyzed']),
        ('Number of Valleys Analyzed', clip['N_Valleys_Analyzed'])
    ]

    for item_name, item_value in clip_items:
        ws[f'A{current_row}'] = item_name
        ws[f'A{current_row}'].font = normal_font
        ws[f'A{current_row}'].border = THIN_BORDER
        ws[f'B{current_row}'] = str(item_value) if item_value is not None else 'N/A'
        ws[f'B{current_row}'].font = normal_font
        ws[f'B{current_row}'].border = THIN_BORDER
        ws[f'C{current_row}'].border = THIN_BORDER
        ws[f'D{current_row}'].border = THIN_BORDER
        current_row += 1

    ws.column_dimensions['A'].width = 35
    ws.column_dimensions['B'].width = 50
    ws.column_dimensions['C'].width = 15
    ws.column_dimensions['D'].width = 15

    apply_all_borders(ws)
    wb.save(output_path)
    print(f"    [OK] Station report saved: {output_path}")


def create_summary_report(station_results, output_path):
    """Create summary report with overall statistics table"""

    wb = openpyxl.Workbook()

    title_font = Font(name=FONT_NAME, size=14, bold=True)
    header_font = Font(name=FONT_NAME, size=11, bold=True, color='FFFFFF')
    normal_font = Font(name=FONT_NAME, size=11)
    bold_font = Font(name=FONT_NAME, size=11, bold=True)

    header_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
    summary_header_fill = PatternFill(start_color='BF8F00', end_color='BF8F00', fill_type='solid')
    good_fill = PatternFill(start_color='C6EFCE', end_color='C6EFCE', fill_type='solid')
    warning_fill = PatternFill(start_color='FFEB9C', end_color='FFEB9C', fill_type='solid')
    bad_fill = PatternFill(start_color='FFC7CE', end_color='FFC7CE', fill_type='solid')
    light_yellow_fill = PatternFill(start_color='FFFACD', end_color='FFFACD', fill_type='solid')

    center_align = Alignment(horizontal='center', vertical='center', wrap_text=True)

    valid_results = {k: v for k, v in station_results.items() if v is not None}

    ws_summary = wb.active
    ws_summary.title = "Summary"

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ws_summary['A1'] = 'Algorithm Comprehensive Evaluation Summary Report'
    ws_summary['A1'].font = title_font
    ws_summary.merge_cells('A1:B1')
    ws_summary['A1'].alignment = center_align
    ws_summary['A1'].border = THIN_BORDER

    ws_summary['A2'] = f'Generated: {timestamp}'
    ws_summary['A2'].font = normal_font
    ws_summary.merge_cells('A2:B2')
    ws_summary['A2'].alignment = center_align
    ws_summary['A2'].border = THIN_BORDER

    current_row = 4
    ws_summary[f'A{current_row}'] = 'OVERALL STATISTICS'
    ws_summary[f'A{current_row}'].font = bold_font
    ws_summary[f'A{current_row}'].fill = summary_header_fill
    ws_summary[f'B{current_row}'].fill = summary_header_fill
    ws_summary.merge_cells(f'A{current_row}:B{current_row}')
    ws_summary[f'A{current_row}'].alignment = center_align
    ws_summary[f'A{current_row}'].border = THIN_BORDER
    current_row += 1

    total_stations = len(station_results)
    success_count = len(valid_results)
    fail_count = total_stations - success_count

    genuine_sig_count = sum(1 for r in valid_results.values()
                          if 'GENUINE_SIGNIFICANT' in r['conclusion']['ML_Assessment'])
    genuine_mod_count = sum(1 for r in valid_results.values()
                          if 'GENUINE_MODERATE' in r['conclusion']['ML_Assessment'])
    uncertain_count = sum(1 for r in valid_results.values()
                         if 'UNCERTAINTY' in r['conclusion']['ML_Assessment'])
    artifact_count = sum(1 for r in valid_results.values()
                        if 'ARTIFACT' in r['conclusion']['ML_Assessment'])
    no_improvement_count = sum(1 for r in valid_results.values()
                              if 'NO_SIGNIFICANT' in r['conclusion']['ML_Assessment'])
    unreliable_count = sum(1 for r in valid_results.values()
                          if r['conclusion']['Overall_Conclusion'] == 'UNRELIABLE')

    success_rate = (genuine_sig_count + genuine_mod_count) / success_count * 100 if success_count > 0 else 0

    summary_items = [
        ('Total Stations', total_stations, None),
        ('Successfully Evaluated', success_count, None),
        ('Evaluation Failed', fail_count, None),
        (None, None, None),
        ('Genuine Significant Improvement', genuine_sig_count, good_fill),
        ('Genuine Moderate Improvement', genuine_mod_count, PatternFill(start_color='D4EDBC', end_color='D4EDBC', fill_type='solid')),
        ('Improvement with Uncertainty', uncertain_count, warning_fill),
        ('Mathematical Artifact', artifact_count, PatternFill(start_color='FFCCCC', end_color='FFCCCC', fill_type='solid')),
        ('No Significant Improvement', no_improvement_count, bad_fill),
        ('Unreliable (Poor Physical Model)', unreliable_count, PatternFill(start_color='D9D9D9', end_color='D9D9D9', fill_type='solid')),
        (None, None, None),
        ('Success Rate (Genuine Improvements)', f'{success_rate:.1f}%', light_yellow_fill)
    ]

    for item_name, item_value, fill in summary_items:
        if item_name is None:
            current_row += 1
            continue
        ws_summary[f'A{current_row}'] = item_name
        ws_summary[f'A{current_row}'].font = normal_font
        ws_summary[f'A{current_row}'].border = THIN_BORDER
        if fill:
            ws_summary[f'A{current_row}'].fill = fill

        ws_summary[f'B{current_row}'] = item_value
        ws_summary[f'B{current_row}'].font = bold_font
        ws_summary[f'B{current_row}'].alignment = center_align
        ws_summary[f'B{current_row}'].border = THIN_BORDER
        if fill:
            ws_summary[f'B{current_row}'].fill = fill

        current_row += 1

    ws_summary.column_dimensions['A'].width = 50
    ws_summary.column_dimensions['B'].width = 30

    ws_detail = wb.create_sheet("Station Details")

    ws_detail['A1'] = 'Station-wise Evaluation Results'
    ws_detail['A1'].font = title_font
    ws_detail.merge_cells('A1:H1')
    ws_detail['A1'].alignment = center_align
    ws_detail['A1'].border = THIN_BORDER

    headers = ['Station', 'Assessment', 'Dim Score(%)', 'Dims>10%', 'Stats(X/4)',
               'Risk', 'Phys Status', 'Confidence']
    for col, header in enumerate(headers, 1):
        cell = ws_detail.cell(3, col)
        cell.value = header
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align
        cell.border = THIN_BORDER
        ws_detail.column_dimensions[get_column_letter(col)].width = 18

    row = 4
    for station_name, results in sorted(valid_results.items()):
        concl = results['conclusion']

        ws_detail.cell(row, 1).value = station_name
        ws_detail.cell(row, 2).value = concl['ML_Assessment']
        ws_detail.cell(row, 3).value = concl.get('Dimension_Score', 0)
        ws_detail.cell(row, 4).value = f"{concl.get('Dimensions_Improved', 0)}/6"
        ws_detail.cell(row, 5).value = concl['Statistical_Evidence_Count']
        ws_detail.cell(row, 6).value = concl['Clipping_Risk']
        ws_detail.cell(row, 7).value = concl['Physical_Model_Status']
        ws_detail.cell(row, 8).value = concl['Confidence_Level']

        assessment = concl['ML_Assessment']
        if 'GENUINE_SIGNIFICANT' in assessment:
            fill = good_fill
        elif 'GENUINE_MODERATE' in assessment:
            fill = PatternFill(start_color='D4EDBC', end_color='D4EDBC', fill_type='solid')
        elif 'UNCERTAINTY' in assessment:
            fill = warning_fill
        elif 'ARTIFACT' in assessment or 'NO_SIGNIFICANT' in assessment:
            fill = bad_fill
        else:
            fill = None

        for col in range(1, 9):
            cell = ws_detail.cell(row, col)
            cell.font = normal_font
            cell.alignment = center_align
            cell.border = THIN_BORDER
            if fill and col == 2:
                cell.fill = fill

        row += 1

    ws_dims = wb.create_sheet("Dimension Scores")

    ws_dims['A1'] = 'Dimension-Based Scores Summary'
    ws_dims['A1'].font = title_font
    ws_dims.merge_cells('A1:H1')
    ws_dims['A1'].alignment = center_align
    ws_dims['A1'].border = THIN_BORDER

    dim_headers = ['Station', 'Efficiency', 'Error', 'Correlation', 'Bias', 'Extreme', 'Relative Err', 'Total']
    for col, header in enumerate(dim_headers, 1):
        cell = ws_dims.cell(3, col)
        cell.value = header
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align
        cell.border = THIN_BORDER
        ws_dims.column_dimensions[get_column_letter(col)].width = 14

    row = 4
    for station_name, results in sorted(valid_results.items()):
        dim_data = results.get('dimension_analysis', {}).get('dimension_scores', {})

        ws_dims.cell(row, 1).value = station_name
        ws_dims.cell(row, 1).font = normal_font
        ws_dims.cell(row, 1).border = THIN_BORDER

        col = 2
        for dim_key in ['efficiency', 'error', 'correlation', 'bias', 'extreme', 'relative_error']:
            score = dim_data.get(dim_key, {}).get('score', 0)
            cell = ws_dims.cell(row, col)
            cell.value = score
            cell.font = normal_font
            cell.alignment = center_align
            cell.border = THIN_BORDER
            if score > 10:
                cell.fill = good_fill
            elif score > 5:
                cell.fill = warning_fill
            elif score < 0:
                cell.fill = bad_fill
            col += 1

        total = results.get('dimension_analysis', {}).get('total_weighted_score', 0)
        cell = ws_dims.cell(row, 8)
        cell.value = total
        cell.font = bold_font
        cell.alignment = center_align
        cell.border = THIN_BORDER
        if total > 20:
            cell.fill = good_fill
        elif total > 10:
            cell.fill = warning_fill

        row += 1

    ws_metrics = wb.create_sheet("Core Metrics")

    ws_metrics['A1'] = '10 Core Metrics Improvement Summary'
    ws_metrics['A1'].font = title_font
    ws_metrics.merge_cells('A1:M1')
    ws_metrics['A1'].alignment = center_align
    ws_metrics['A1'].border = THIN_BORDER

    metrics_list = ['NSE', 'RMSE', 'MAE', 'MedAE', 'MAPE', 'sMAPE',
                   'R2', 'PBIAS', 'd', 'KGE', 'SS', 'P95AE']

    all_headers = ['Station'] + metrics_list
    for col, header in enumerate(all_headers, 1):
        cell = ws_metrics.cell(3, col)
        cell.value = header
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align
        cell.border = THIN_BORDER
        ws_metrics.column_dimensions[get_column_letter(col)].width = 10

    row = 4
    for station_name, results in sorted(valid_results.items()):
        improvements = results.get('improvements', {})

        ws_metrics.cell(row, 1).value = station_name
        ws_metrics.cell(row, 1).font = normal_font
        ws_metrics.cell(row, 1).border = THIN_BORDER

        for col, metric in enumerate(metrics_list, 2):
            imp_key = f'{metric}_Improvement_Pct'
            imp_value = improvements.get(imp_key, 0)
            cell = ws_metrics.cell(row, col)
            cell.value = round(imp_value, 1)
            cell.font = normal_font
            cell.alignment = center_align
            cell.border = THIN_BORDER
            if imp_value > 10:
                cell.fill = good_fill
            elif imp_value > 0:
                cell.fill = warning_fill
            elif imp_value < 0:
                cell.fill = bad_fill

        row += 1

    ws_stats = wb.create_sheet("Statistical Tests")

    ws_stats['A1'] = 'Statistical Tests Summary (Including KSPA)'
    ws_stats['A1'].font = title_font
    ws_stats.merge_cells('A1:F1')
    ws_stats['A1'].alignment = center_align
    ws_stats['A1'].border = THIN_BORDER

    stat_headers = ['Station', 'DM Test', 't-Test', 'Wilcoxon', 'KSPA', 'Evidence']
    for col, header in enumerate(stat_headers, 1):
        cell = ws_stats.cell(3, col)
        cell.value = header
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center_align
        cell.border = THIN_BORDER
        ws_stats.column_dimensions[get_column_letter(col)].width = 18

    row = 4
    for station_name, results in sorted(valid_results.items()):
        dm = results['dm_test']
        paired = results['paired_test']
        kspa = results['kspa_test']
        concl = results['conclusion']

        ws_stats.cell(row, 1).value = station_name
        ws_stats.cell(row, 2).value = dm['DM_Better_Model']
        ws_stats.cell(row, 3).value = paired['Paired_t_Significant']
        ws_stats.cell(row, 4).value = paired['Wilcoxon_Significant']
        ws_stats.cell(row, 5).value = kspa['KSPA_Better_Model']
        ws_stats.cell(row, 6).value = concl['Statistical_Evidence_Count']

        for col in range(1, 7):
            cell = ws_stats.cell(row, col)
            cell.font = normal_font
            cell.alignment = center_align
            cell.border = THIN_BORDER

        row += 1

    for ws in wb.worksheets:
        apply_all_borders(ws)

    wb.save(output_path)
    print(f"[OK] Summary report saved: {output_path}")


def main():
    """Main function"""

    print("\n" + "="*60)
    print("Algorithm Comprehensive Evaluation System v3.0")
    print("(Streamlined 10 Core Metrics with KSPA Test)")
    print("="*60 + "\n")

    input_folder = r"J:\The Third Paper\UHSLC Data\Results for Modelling\Random Forest"
    output_folder = r"J:\The Third Paper\UHSLC Data\Results for Modelling"
    report_folder = r"J:\The Third Paper\UHSLC Data\Results for Modelling\Random Forest Report"

    summary_filename = "Random Forest Comprehensive Evaluation Report.xlsx"
    summary_path = os.path.join(output_folder, summary_filename)

    print(f"Input Folder: {input_folder}")
    print(f"Output Folder: {output_folder}")
    print(f"Report Folder: {report_folder}")
    print(f"Summary Filename: {summary_filename}\n")

    if not os.path.exists(input_folder):
        print(f"[FAIL] Error: Input folder does not exist: {input_folder}")
        return

    if not os.path.exists(output_folder):
        print(f"[FAIL] Error: Output folder does not exist: {output_folder}")
        return

    if not os.path.exists(report_folder):
        os.makedirs(report_folder)
        print(f"[OK] Created report folder: {report_folder}\n")

    excel_files = glob.glob(os.path.join(input_folder, "*.xlsx"))

    if not excel_files:
        print(f"[FAIL] Error: No Excel files found in {input_folder}")
        return

    print(f"Found {len(excel_files)} Excel files\n")
    print("="*60)
    print("Starting station data processing...")
    print("="*60 + "\n")

    station_results = {}

    for i, file_path in enumerate(excel_files, 1):
        station_name = os.path.basename(file_path).replace('_Random Forest_Result.xlsx', '').replace('.xlsx', '')

        print(f"[{i}/{len(excel_files)}] Processing station: {station_name}")

        evaluator = ComprehensiveEvaluation(file_path, station_name)
        result = evaluator.comprehensive_evaluation()

        if result:
            station_results[station_name] = result

            station_report_path = os.path.join(report_folder, f"{station_name}_Detailed_Report.xlsx")
            create_station_report(station_name, result, station_report_path)
            print(f"  [OK] Completed\n")
        else:
            station_results[station_name] = None
            print(f"  [FAIL] Failed\n")

    if station_results:
        create_summary_report(station_results, summary_path)

        print("\n" + "="*60)
        print("Evaluation Complete Summary")
        print("="*60)

        valid_results = {k: v for k, v in station_results.items() if v is not None}

        print(f"\nTotal Stations: {len(excel_files)}")
        print(f"Successfully Evaluated: {len(valid_results)}")
        print(f"Evaluation Failed: {len(excel_files) - len(valid_results)}")

        if valid_results:
            genuine_sig_count = sum(1 for r in valid_results.values()
                              if 'GENUINE_SIGNIFICANT' in r['conclusion']['ML_Assessment'])
            genuine_mod_count = sum(1 for r in valid_results.values()
                              if 'GENUINE_MODERATE' in r['conclusion']['ML_Assessment'])
            artifact_count = sum(1 for r in valid_results.values()
                                if 'ARTIFACT' in r['conclusion']['ML_Assessment'])
            uncertain_count = sum(1 for r in valid_results.values()
                                 if 'UNCERTAINTY' in r['conclusion']['ML_Assessment'])
            no_improvement_count = sum(1 for r in valid_results.values()
                                      if 'NO_SIGNIFICANT' in r['conclusion']['ML_Assessment'])
            unreliable_count = sum(1 for r in valid_results.values()
                                  if r['conclusion']['Overall_Conclusion'] == 'UNRELIABLE')

            print(f"\nConclusion Distribution:")
            print(f"  - Genuine Significant Improvement: {genuine_sig_count} stations")
            print(f"  - Genuine Moderate Improvement: {genuine_mod_count} stations")
            print(f"  - Improvement with Uncertainty: {uncertain_count} stations")
            print(f"  - Mathematical Artifact: {artifact_count} stations")
            print(f"  - No Significant Improvement: {no_improvement_count} stations")
            print(f"  - Unreliable (Poor Physical Model): {unreliable_count} stations")

            print(f"\nFiles Saved:")
            print(f"  - Summary Report: {summary_path}")
            print(f"  - Station Reports: {report_folder}\\")
            print(f"\n{'='*60}\n")
    else:
        print("\n[FAIL] No stations successfully evaluated, no report generated\n")


if __name__ == "__main__":
    main()
