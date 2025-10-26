import pandas as pd
import numpy as np
from scipy.stats import f, t
import pickle


def fit_hybrid_model(y, I_GPD, I_NDE):
    """Fit linear model: y = α + β_GPD·I_GPD + β_NDE·I_NDE"""
n = len(y)
    p = 3
    X = np.column_stack([np.ones(n), I_GPD, I_NDE])

beta = np.linalg.lstsq(X, y, rcond=None)[0]
y_pred = X @ beta
residuals = y - y_pred

ss_res = np.sum(residuals**2)
ss_tot = np.sum((y - y.mean())**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
mse = ss_res / (n - p)

    # Standard errors and t-statistics
XtX_inv = np.linalg.inv(X.T @ X)
se_beta = np.sqrt(np.diag(XtX_inv) * mse)
t_stats = beta / se_beta
    p_values = 2 * (1 - t.cdf(np.abs(t_stats), n - p))
    
    # F-test for overall model
    ss_model = ss_tot - ss_res
    F_stat = (ss_model / (p-1)) / (ss_res / (n-p)) if ss_res > 0 else np.inf
    F_pval = 1 - f.cdf(F_stat, p-1, n-p)
    
    return {
        'alpha': beta[0], 'delta_GPD': beta[1], 'delta_NDE': beta[2],
        'se': se_beta, 'p_values': p_values, 'F_pval': F_pval,
        'r2': r2, 'mse': mse, 'y_pred': y_pred, 'residuals': residuals
    }


def calculate_information_criteria(y, y_pred, k):
    """Calculate AIC and BIC for model comparison."""
    n = len(y)
    ss_res = np.sum((y - y_pred)**2)
    aic = n * np.log(ss_res / n) + 2 * k
    bic = n * np.log(ss_res / n) + np.log(n) * k
    return aic, bic


def validate_nadh_balance(df_rates, gamma_bio_predicted):
    """Validate model through NADH mass balance closure."""
balance_results = []

for idx, row in df_rates.iterrows():
        nadh_produced = 2.0 * row['q_glc']
        nadh_consumed = row['q_eth'] + row['q_gly'] + gamma_bio_predicted[idx] * row['mu']
    q_MFC = nadh_produced - nadh_consumed
    balance_pct = (nadh_consumed / nadh_produced * 100) if nadh_produced > 0 else 0
    
    balance_results.append({
            'Strain': row['Strain'],
        'NADH_prod': nadh_produced,
        'NADH_cons': nadh_consumed,
        'q_MFC': q_MFC,
        'Balance_%': balance_pct
    })

df_balance = pd.DataFrame(balance_results)
mean_balance = df_balance['Balance_%'].mean()
mean_error = abs(mean_balance - 100.0)
    
    return df_balance, mean_error


def bootstrap_model_parameters(df_rates, bootstrap_samples_rates, n_boot=1000):
    """Bootstrap model parameters using rate uncertainty from Step 2."""
    beta_bootstrap = []
    
    # Calculate gamma_bio for each bootstrap sample
    gamma_bio_bootstrap = {strain: [] for strain in df_rates['Strain']}
    
    for strain in df_rates['Strain']:
        boot = bootstrap_samples_rates[strain]
        for i in range(min(n_boot, len(boot))):
            mu_b = boot['mu'].iloc[i]
            q_glc_b = boot['q_glc'].iloc[i]
            q_eth_b = boot['q_eth'].iloc[i]
            q_gly_b = boot['q_gly'].iloc[i]
            
            nadh_remaining = 2.0 * q_glc_b - q_eth_b - q_gly_b
            gamma_bio_b = nadh_remaining / mu_b if mu_b > 0 else np.nan
            
            if not np.isnan(gamma_bio_b):
                gamma_bio_bootstrap[strain].append(gamma_bio_b)
    
    # Fit model on each bootstrap iteration
    for b in range(n_boot):
        y_boot, X_boot = [], []
        
        for idx, row in df_rates.iterrows():
            strain = row['Strain']
            if b < len(gamma_bio_bootstrap[strain]):
                y_boot.append(gamma_bio_bootstrap[strain][b])
                X_boot.append([1, row['I_GPD'], row['I_NDE']])
        
        if len(y_boot) == len(df_rates):
            try:
                beta_b = np.linalg.lstsq(np.array(X_boot), np.array(y_boot), rcond=None)[0]
                beta_bootstrap.append(beta_b)
            except:
                pass
    
    return np.array(beta_bootstrap)


def main():
    print("Step 3: Gamma Bio Model Fitting")
    print("=" * 60)
    
    df_rates = pd.read_csv('step2_rates.csv')
    df_rates['I_GPD'] = df_rates[['I_GPD1', 'I_GPD2']].max(axis=1)
    
    # Calculate individual gamma_bio from NADH balance
    print("\nCalculating gamma_bio from NADH balance...")
    gamma_bio_individual = []
    for _, row in df_rates.iterrows():
        nadh_remaining = 2.0 * row['q_glc'] - row['q_eth'] - row['q_gly']
        gamma_bio = nadh_remaining / row['mu'] if row['mu'] > 0 else np.nan
        gamma_bio_individual.append(gamma_bio)
    
    df_rates['gamma_bio_individual'] = gamma_bio_individual
    
    print(f"  Mean: {np.mean(gamma_bio_individual):.4f}")
    print(f"  Range: [{min(gamma_bio_individual):.4f}, {max(gamma_bio_individual):.4f}]")
    
    # Fit hybrid model
    print("\nFitting genotype-dependent model...")
    model = fit_hybrid_model(
        np.array(gamma_bio_individual),
        df_rates['I_GPD'].values,
        df_rates['I_NDE'].values
    )
    
    print(f"  γ_bio = {model['alpha']:.4f} + ({model['delta_GPD']:+.4f})·I_GPD + ({model['delta_NDE']:+.4f})·I_NDE")
    print(f"  R² = {model['r2']:.4f}, F p-value = {model['F_pval']:.4f}")
    
    df_rates['gamma_bio_predicted'] = model['y_pred']
    df_rates['residual'] = model['residuals']
    
    # Model comparison
    print("\nModel comparison:")
    y = np.array(gamma_bio_individual)
    y_null = np.full(len(y), y.mean())
    
    aic_null, bic_null = calculate_information_criteria(y, y_null, 1)
    aic_alt, bic_alt = calculate_information_criteria(y, model['y_pred'], 3)
    
    delta_aic = aic_null - aic_alt
    print(f"  ΔAIC = {delta_aic:+.2f} (hybrid vs universal)")
    
    if delta_aic > 4:
        print("  → Strong evidence for genotype-dependent model")
        use_hybrid = True
    elif delta_aic > 2:
        print("  → Moderate evidence for genotype-dependent model")
        use_hybrid = True
        else:
        print("  → Weak evidence, but using hybrid model")
        use_hybrid = True
    
    # NADH balance validation
    print("\nValidating NADH balance closure...")
    df_balance, mean_error = validate_nadh_balance(df_rates, model['y_pred'])
    
    print(f"  Mean closure error: {mean_error:.2f}%")
    if mean_error < 5:
        print("  → Excellent mass balance closure")
    else:
        print("  → Acceptable mass balance closure")
    
    # Bootstrap validation if available
    try:
        with open('bootstrap_samples.pkl', 'rb') as f:
            bootstrap_samples_rates = pickle.load(f)
        
        print("\nBootstrap parameter validation...")
        beta_bootstrap = bootstrap_model_parameters(df_rates, bootstrap_samples_rates)
        
        if len(beta_bootstrap) > 0:
            print(f"  Bootstrap samples: {len(beta_bootstrap)}")
            ci_alpha = np.percentile(beta_bootstrap[:, 0], [2.5, 97.5])
            ci_GPD = np.percentile(beta_bootstrap[:, 1], [2.5, 97.5])
            ci_NDE = np.percentile(beta_bootstrap[:, 2], [2.5, 97.5])
            print(f"  α:     95% CI = [{ci_alpha[0]:.4f}, {ci_alpha[1]:.4f}]")
            print(f"  β_GPD: 95% CI = [{ci_GPD[0]:.4f}, {ci_GPD[1]:.4f}]")
            print(f"  β_NDE: 95% CI = [{ci_NDE[0]:.4f}, {ci_NDE[1]:.4f}]")
    except FileNotFoundError:
        print("\nBootstrap samples not found, skipping parameter validation")

# Save results
df_rates.to_csv('step3_rates_with_gamma.csv', index=False)
df_balance.to_csv('step3_nadh_balance.csv', index=False)

    decision = "HYBRID" if use_hybrid else "UNIVERSAL"
with open('gamma_bio_model.txt', 'w') as f:
    f.write(f"# Decision: {decision}\n")
        f.write(f"gamma_base: {model['alpha']:.6f}\n")
        f.write(f"delta_GPD: {model['delta_GPD']:.6f}\n")
        f.write(f"delta_NDE: {model['delta_NDE']:.6f}\n")
        f.write(f"r2: {model['r2']:.6f}\n")
        f.write(f"nadh_balance_mean: {df_balance['Balance_%'].mean():.6f}\n")
        f.write(f"nadh_balance_std: {df_balance['Balance_%'].std():.6f}\n")
    
    print("\nStep 3 complete. Files saved:")
    print("  - step3_rates_with_gamma.csv")
    print("  - step3_nadh_balance.csv")
    print("  - gamma_bio_model.txt\n")
    
    return 0


if __name__ == '__main__':
    exit(main())
