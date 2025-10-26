import pandas as pd
import numpy as np
from scipy.stats import f as f_dist, t as t_dist
import json


def fit_linear_model(y, I_GPD, I_NDE):
    """Fit: y = α + Δ_GPD·I_GPD + Δ_NDE·I_NDE"""
    n, p = len(y), 3
    X = np.column_stack([np.ones(n), I_GPD, I_NDE])
    
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    y_pred = X @ coef
    residuals = y - y_pred
    
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    r2_adj = 1 - (1 - r2) * (n - 1) / (n - p) if n > p else 0
    
    mse = ss_res / (n - p)
    XtX_inv = np.linalg.inv(X.T @ X)
    se_coef = np.sqrt(np.diag(XtX_inv) * mse)
    
    t_stats = coef / se_coef
    p_values = 2 * (1 - t_dist.cdf(np.abs(t_stats), n - p))
    
    ss_model = ss_tot - ss_res
    F_stat = (ss_model / (p-1)) / (ss_res / (n-p)) if ss_res > 0 else np.inf
    F_pval = 1 - f_dist.cdf(F_stat, p-1, n-p)
    
    return {
        'alpha': coef[0], 'delta_GPD': coef[1], 'delta_NDE': coef[2],
        'se': se_coef, 'p_values': p_values, 'R2': r2, 'R2_adj': r2_adj,
        'F_stat': F_stat, 'F_pval': F_pval, 'y_pred': y_pred, 'residuals': residuals
    }


def fit_glycerol_model(y, I_GPD1, I_GPD2, I_NDE):
    """Fit isoform-specific model: y = α + Δ_GPD1·I_GPD1 + Δ_GPD2·I_GPD2 + Δ_NDE·I_NDE"""
    n, p = len(y), 4
    X = np.column_stack([np.ones(n), I_GPD1, I_GPD2, I_NDE])
    
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    y_pred = X @ coef
    residuals = y - y_pred
    
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    r2_adj = 1 - (1 - r2) * (n - 1) / (n - p) if n > p else 0
    
    mse = ss_res / (n - p)
    XtX_inv = np.linalg.inv(X.T @ X)
    se_coef = np.sqrt(np.diag(XtX_inv) * mse)
    
    t_stats = coef / se_coef
    p_values = 2 * (1 - t_dist.cdf(np.abs(t_stats), n - p))
    
    ss_model = ss_tot - ss_res
    F_stat = (ss_model / (p-1)) / (ss_res / (n-p)) if ss_res > 0 else np.inf
    F_pval = 1 - f_dist.cdf(F_stat, p-1, n-p)
    
    return {
        'alpha': coef[0], 'delta_GPD1': coef[1], 'delta_GPD2': coef[2], 'delta_NDE': coef[3],
        'se': se_coef, 'p_values': p_values, 'R2': r2, 'R2_adj': r2_adj,
        'F_stat': F_stat, 'F_pval': F_pval, 'y_pred': y_pred, 'residuals': residuals
    }


def main():
    print("Step 4: Genetic Perturbation Models")
    print("=" * 60)
    
    df_rates = pd.read_csv('step3_rates_with_gamma.csv')
    
    # Load gamma_bio model
    with open('gamma_bio_model.txt', 'r') as f:
        lines = f.readlines()
        gamma_base = float(lines[1].strip().split(': ')[1])
        delta_GPD_gamma = float(lines[2].strip().split(': ')[1])
        delta_NDE_gamma = float(lines[3].strip().split(': ')[1])
    
    if 'I_GPD' not in df_rates.columns:
        df_rates['I_GPD'] = df_rates[['I_GPD1', 'I_GPD2']].max(axis=1)
    
    print("\nFitting genetic models...")
models = {}

    # Fit standard phenotypes
for phenotype in ['mu', 'q_glc', 'q_eth']:
        models[phenotype] = fit_linear_model(
        df_rates[phenotype].values,
        df_rates['I_GPD'].values,
        df_rates['I_NDE'].values
    )
        df_rates[f'{phenotype}_pred'] = models[phenotype]['y_pred']
        df_rates[f'{phenotype}_resid'] = models[phenotype]['residuals']

    # Fit glycerol with isoform specificity
gly_model = fit_glycerol_model(
    df_rates['q_gly'].values,
    df_rates['I_GPD1'].values,
    df_rates['I_GPD2'].values,
    df_rates['I_NDE'].values
)
models['q_gly'] = gly_model
df_rates['q_gly_pred'] = gly_model['y_pred']
df_rates['q_gly_resid'] = gly_model['residuals']

    # Summary
    print("\nModel Summary:")
    print(f"{'Phenotype':<10} {'R²':<8} {'F p-value':<12} {'Quality'}")
    print("-" * 50)
    
for phenotype in ['mu', 'q_glc', 'q_eth', 'q_gly']:
    model = models[phenotype]
        quality = "Excellent" if model['R2'] >= 0.9 else "Good" if model['R2'] >= 0.7 else "Acceptable"
        print(f"{phenotype:<10} {model['R2']:>7.4f} {model['F_pval']:>11.4f} {quality}")
    
    # Check glycerol isoform effects
    print("\nGlycerol isoform effects:")
    gpd1_effect = abs(gly_model['delta_GPD1'] / gly_model['alpha'] * 100)
    gpd2_effect = abs(gly_model['delta_GPD2'] / gly_model['alpha'] * 100)
    print(f"  GPD1: {gpd1_effect:.1f}% effect")
    print(f"  GPD2: {gpd2_effect:.1f}% effect")
    
    # Save results
df_rates.to_csv('step4_fitted_models.csv', index=False)

model_params = {
    'gamma_bio': {
        'base': float(gamma_base),
        'delta_GPD': float(delta_GPD_gamma),
        'delta_NDE': float(delta_NDE_gamma)
    },
    'mu': {
        'alpha': float(models['mu']['alpha']),
        'delta_GPD': float(models['mu']['delta_GPD']),
        'delta_NDE': float(models['mu']['delta_NDE']),
            'R2': float(models['mu']['R2'])
    },
    'q_glc': {
        'alpha': float(models['q_glc']['alpha']),
        'delta_GPD': float(models['q_glc']['delta_GPD']),
        'delta_NDE': float(models['q_glc']['delta_NDE']),
            'R2': float(models['q_glc']['R2'])
    },
    'q_eth': {
        'alpha': float(models['q_eth']['alpha']),
        'delta_GPD': float(models['q_eth']['delta_GPD']),
        'delta_NDE': float(models['q_eth']['delta_NDE']),
            'R2': float(models['q_eth']['R2'])
    },
    'q_gly': {
        'alpha': float(gly_model['alpha']),
        'delta_GPD1': float(gly_model['delta_GPD1']),
        'delta_GPD2': float(gly_model['delta_GPD2']),
        'delta_NDE': float(gly_model['delta_NDE']),
            'R2': float(gly_model['R2'])
    }
}

with open('model_parameters.json', 'w') as f:
    json.dump(model_params, f, indent=2)

    print("\nStep 4 complete. Files saved:")
    print("  - step4_fitted_models.csv")
    print("  - model_parameters.json\n")
    
    return 0


if __name__ == '__main__':
    exit(main())
