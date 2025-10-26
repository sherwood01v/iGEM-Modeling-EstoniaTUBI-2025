import pandas as pd
import numpy as np
from scipy import integrate
import pickle


def get_strain_groups():
    """Define strain groupings and genetic indicators."""
    strain_groups = {
        'Dom90': ['Dom90 1', 'Dom90 2'],
        'NDE1': ['NDE1 3', 'NDE1 4'],
        'NDE2': ['NDE2 3', 'NDE2 5'],
        'GPD1': ['GPD1 7', 'GPD1 8'],
        'GPD2': ['GPD2 1', 'GPD2 2']
    }
    
    genetic_indicators = {
        'Dom90': {'I_GPD1': 0, 'I_GPD2': 0, 'I_NDE': 0},
        'NDE1':  {'I_GPD1': 0, 'I_GPD2': 0, 'I_NDE': 1},
        'NDE2':  {'I_GPD1': 0, 'I_GPD2': 0, 'I_NDE': 1},
        'GPD1':  {'I_GPD1': 1, 'I_GPD2': 0, 'I_NDE': 0},
        'GPD2':  {'I_GPD1': 0, 'I_GPD2': 1, 'I_NDE': 0}
    }
    
    return strain_groups, genetic_indicators


def bootstrap_rates(biomass_df, glucose_df, ethanol_df, glycerol_df,
                    time_window, replicates, idx_start, idx_end, n_bootstrap=1000):
    """
    Bootstrap specific rates by resampling biological replicates.
    Preserves temporal structure while providing uncertainty estimates.
    """
    np.random.seed(42)
    n_reps = len(replicates)
    bootstrap_results = []
    
    for _ in range(n_bootstrap):
        boot_rep_idx = np.random.choice(n_reps, size=n_reps, replace=True)
        boot_replicates = [replicates[i] for i in boot_rep_idx]
        
        X_data = biomass_df.loc[idx_start:idx_end, boot_replicates].values
        glc_data = glucose_df.loc[idx_start:idx_end, boot_replicates].values
        eth_data = ethanol_df.loc[idx_start:idx_end, boot_replicates].values
        gly_data = glycerol_df.loc[idx_start:idx_end, boot_replicates].values
        
        X_mean = np.nanmean(X_data, axis=1)
        glc_mean = np.nanmean(glc_data, axis=1)
        eth_mean = np.nanmean(eth_data, axis=1)
        gly_mean = np.nanmean(gly_data, axis=1)
        
        mu_boot = np.log(X_mean[-1] / X_mean[0]) / (time_window[-1] - time_window[0]) if X_mean[-1] > X_mean[0] else 0.0
        integral_X_boot = integrate.trapezoid(X_mean, time_window)
        
        if integral_X_boot > 0:
            q_glc_boot = (glc_mean[0] - glc_mean[-1]) / integral_X_boot
            q_eth_boot = (eth_mean[-1] - eth_mean[0]) / integral_X_boot
            q_gly_boot = (gly_mean[-1] - gly_mean[0]) / integral_X_boot
        else:
            q_glc_boot = q_eth_boot = q_gly_boot = 0.0
        
        bootstrap_results.append({
            'mu': mu_boot,
            'q_glc': q_glc_boot,
            'q_eth': q_eth_boot,
            'q_gly': q_gly_boot
        })
    
    df_boot = pd.DataFrame(bootstrap_results)
    
    return {
        'mu_ci': np.percentile(df_boot['mu'], [2.5, 97.5]),
        'q_glc_ci': np.percentile(df_boot['q_glc'], [2.5, 97.5]),
        'q_eth_ci': np.percentile(df_boot['q_eth'], [2.5, 97.5]),
        'q_gly_ci': np.percentile(df_boot['q_gly'], [2.5, 97.5]),
        'bootstrap_samples': df_boot
    }


def calculate_rates(strain_name, replicates, biomass, glucose, ethanol, glycerol,
                   time_window, idx_start, idx_end):
    """Calculate point estimates and bootstrap confidence intervals for rates."""
    X_data = biomass.loc[idx_start:idx_end, replicates].values
    glc_data = glucose.loc[idx_start:idx_end, replicates].values
    eth_data = ethanol.loc[idx_start:idx_end, replicates].values
    gly_data = glycerol.loc[idx_start:idx_end, replicates].values
    
    X_mean = np.nanmean(X_data, axis=1)
    glc_mean = np.nanmean(glc_data, axis=1)
    eth_mean = np.nanmean(eth_data, axis=1)
    gly_mean = np.nanmean(gly_data, axis=1)
    
    # Point estimates
    mu = np.log(X_mean[-1] / X_mean[0]) / (time_window[-1] - time_window[0]) if X_mean[-1] > X_mean[0] else 0.0
    integral_X = integrate.trapezoid(X_mean, time_window)
    
    if integral_X > 0:
        q_glc = (glc_mean[0] - glc_mean[-1]) / integral_X
        q_eth = (eth_mean[-1] - eth_mean[0]) / integral_X
        q_gly = (gly_mean[-1] - gly_mean[0]) / integral_X
    else:
        q_glc = q_eth = q_gly = 0.0
    
    # Bootstrap confidence intervals
    boot_results = bootstrap_rates(
        biomass, glucose, ethanol, glycerol,
        time_window, replicates, idx_start, idx_end
    )
    
    mu_ci = boot_results['mu_ci']
    q_glc_ci = boot_results['q_glc_ci']
    q_eth_ci = boot_results['q_eth_ci']
    q_gly_ci = boot_results['q_gly_ci']
    
    return {
        'mu': mu, 'mu_ci_low': mu_ci[0], 'mu_ci_high': mu_ci[1],
        'mu_se': (mu_ci[1] - mu_ci[0]) / (2 * 1.96),
        'q_glc': q_glc, 'q_glc_ci_low': q_glc_ci[0], 'q_glc_ci_high': q_glc_ci[1],
        'q_glc_se': (q_glc_ci[1] - q_glc_ci[0]) / (2 * 1.96),
        'q_eth': q_eth, 'q_eth_ci_low': q_eth_ci[0], 'q_eth_ci_high': q_eth_ci[1],
        'q_eth_se': (q_eth_ci[1] - q_eth_ci[0]) / (2 * 1.96),
        'q_gly': q_gly, 'q_gly_ci_low': q_gly_ci[0], 'q_gly_ci_high': q_gly_ci[1],
        'q_gly_se': (q_gly_ci[1] - q_gly_ci[0]) / (2 * 1.96),
        'bootstrap_samples': boot_results['bootstrap_samples']
    }


def main():
    print("Step 2: Rate Calculation")
    print("=" * 60)
    
    # Load data
    biomass = pd.read_csv('biomass_gDW_L.csv')
    glucose = pd.read_csv('glucose_mM.csv')
    ethanol = pd.read_csv('ethanol_mM.csv')
    glycerol = pd.read_csv('glycerol_mM.csv')
    
    strain_groups, genetic_indicators = get_strain_groups()
    
    # Define analysis window (exponential growth phase)
    time = biomass['time_h'].values
    t_start, t_end = 0.0, 24.0
    idx_start = np.where(time == t_start)[0][0]
    idx_end = np.where(time == t_end)[0][0]
    time_window = time[idx_start:idx_end+1]
    
    print(f"\nAnalyzing time window: {t_start}-{t_end} hours")
    print("Computing rates with bootstrap CI (n=1000)...\n")
    
    results = []
    bootstrap_samples_all = {}
    
    for strain_name, replicates in strain_groups.items():
        rate_data = calculate_rates(
            strain_name, replicates, biomass, glucose, ethanol, glycerol,
            time_window, idx_start, idx_end
        )
        
        bootstrap_samples_all[strain_name] = rate_data.pop('bootstrap_samples')
        
        rate_data.update({
            'Strain': strain_name,
            **genetic_indicators[strain_name]
        })
        
        results.append(rate_data)
        
        # Progress update
        print(f"{strain_name}: μ = {rate_data['mu']:.4f} h⁻¹, "
              f"q_glc = {rate_data['q_glc']:.4f} mmol/(g·h)")
    
    df_rates = pd.DataFrame(results)
    
    # Validation checks
    print("\nValidation:")
    invalid = []
    for _, row in df_rates.iterrows():
        if not (0.05 <= row['mu'] <= 0.40):
            invalid.append(f"{row['Strain']}: growth rate out of range")
        y_eth = row['q_eth'] / row['q_glc'] if row['q_glc'] > 0 else 0
        if y_eth > 2.0:
            invalid.append(f"{row['Strain']}: ethanol yield exceeds stoichiometry")
    
    if invalid:
        print("  Warnings:")
        for warning in invalid:
            print(f"    - {warning}")
    else:
        print("  All biological constraints satisfied")
    
    # Save results
    df_rates.to_csv('step2_rates.csv', index=False)
    with open('bootstrap_samples.pkl', 'wb') as f:
        pickle.dump(bootstrap_samples_all, f)
    
    print("\nStep 2 complete. Files saved:")
    print("  - step2_rates.csv")
    print("  - bootstrap_samples.pkl\n")
    
    return 0


if __name__ == '__main__':
    exit(main())
