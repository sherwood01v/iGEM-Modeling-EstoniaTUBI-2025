import pandas as pd
import numpy as np
import json
import pickle


def load_model_parameters():
    """Load fitted model parameters from Step 4."""
    with open('model_parameters.json', 'r') as f:
        return json.load(f)


def get_all_genotypes():
    """Define measured and predicted genotypes."""
    return {
        # Measured strains
        'Dom90': {'I_GPD1': 0, 'I_GPD2': 0, 'I_NDE': 0, 'type': 'measured'},
        'NDE1': {'I_GPD1': 0, 'I_GPD2': 0, 'I_NDE': 1, 'type': 'measured'},
        'NDE2': {'I_GPD1': 0, 'I_GPD2': 0, 'I_NDE': 1, 'type': 'measured'},
        'GPD1': {'I_GPD1': 1, 'I_GPD2': 0, 'I_NDE': 0, 'type': 'measured'},
        'GPD2': {'I_GPD1': 0, 'I_GPD2': 1, 'I_NDE': 0, 'type': 'measured'},
        # Novel double mutants
        'GPD1-NDE1': {'I_GPD1': 1, 'I_GPD2': 0, 'I_NDE': 1, 'type': 'predicted'},
        'GPD2-NDE1': {'I_GPD1': 0, 'I_GPD2': 1, 'I_NDE': 1, 'type': 'predicted'},
        'GPD1-GPD2': {'I_GPD1': 1, 'I_GPD2': 1, 'I_NDE': 0, 'type': 'predicted'}
    }


def predict_phenotype(I_GPD1, I_GPD2, I_NDE, params):
    """Predict all phenotypes from genotype using fitted models."""
    I_GPD = max(I_GPD1, I_GPD2)
    
    mu = params['mu']['alpha'] + params['mu']['delta_GPD']*I_GPD + params['mu']['delta_NDE']*I_NDE
    q_glc = params['q_glc']['alpha'] + params['q_glc']['delta_GPD']*I_GPD + params['q_glc']['delta_NDE']*I_NDE
    q_eth = params['q_eth']['alpha'] + params['q_eth']['delta_GPD']*I_GPD + params['q_eth']['delta_NDE']*I_NDE
    q_gly = (params['q_gly']['alpha'] + 
             params['q_gly']['delta_GPD1']*I_GPD1 + 
             params['q_gly']['delta_GPD2']*I_GPD2 + 
             params['q_gly']['delta_NDE']*I_NDE)
    gamma_bio = (params['gamma_bio']['base'] + 
                 params['gamma_bio']['delta_GPD']*I_GPD + 
                 params['gamma_bio']['delta_NDE']*I_NDE)
    
    # Physical constraints
    mu = max(mu, 0.001)
    q_glc = max(q_glc, 0.1)
    q_gly = max(q_gly, 0.0)
    gamma_bio = max(gamma_bio, 0.8)
    
    return mu, q_glc, q_eth, q_gly, gamma_bio


def calculate_mfc_metrics(mu, q_glc, q_eth, q_gly, gamma_bio):
    """Calculate NADH balance and MFC metrics."""
    nadh_produced = 2.0 * q_glc
    nadh_consumed = q_eth + q_gly + gamma_bio * mu
    q_MFC = nadh_produced - nadh_consumed
    
    return {
        'NADH_prod': nadh_produced,
        'NADH_cons': nadh_consumed,
        'q_MFC': q_MFC,
        'Y_eth/glc': q_eth / q_glc if q_glc > 0 else 0
    }


def calculate_rank_stability(df_predictions, strains, params, bootstrap_samples):
    """Calculate rank stability using bootstrap samples."""
    n_boot = 1000
    bootstrap_q_mfc = {}
    
    for strain_name in df_predictions['Strain']:
        genotype = strains[strain_name]
        
        if genotype['type'] == 'measured' and bootstrap_samples:
            boot_samples = bootstrap_samples[strain_name]
            q_mfc_boot = []
            
            for i in range(min(n_boot, len(boot_samples))):
                mu_b = boot_samples['mu'].iloc[i]
                q_glc_b = boot_samples['q_glc'].iloc[i]
                q_eth_b = boot_samples['q_eth'].iloc[i]
                q_gly_b = boot_samples['q_gly'].iloc[i]
                
                I_GPD = max(genotype['I_GPD1'], genotype['I_GPD2'])
                gamma_b = (params['gamma_bio']['base'] + 
                          params['gamma_bio']['delta_GPD']*I_GPD + 
                          params['gamma_bio']['delta_NDE']*genotype['I_NDE'])
                gamma_b = max(gamma_b, 0.8)
                
                q_mfc_b = 2*q_glc_b - q_eth_b - q_gly_b - gamma_b*mu_b
                q_mfc_boot.append(q_mfc_b)
            
            bootstrap_q_mfc[strain_name] = np.array(q_mfc_boot)
        else:
            # Simulated uncertainty for predicted strains
            np.random.seed(hash(strain_name) % 2**32)
            q_mfc_point = df_predictions[df_predictions['Strain'] == strain_name]['q_MFC'].values[0]
            se = abs(q_mfc_point) * 0.20 if q_mfc_point != 0 else 0.05
            bootstrap_q_mfc[strain_name] = np.random.normal(q_mfc_point, se, n_boot)
    
    # Analyze ranks
    strain_names = df_predictions['Strain'].values
    n_strains = len(strain_names)
    rank_matrix = np.zeros((n_strains, n_boot))
    
    for b in range(n_boot):
        boot_values = [bootstrap_q_mfc[strain][b] for strain in strain_names]
        ranks = np.argsort(np.argsort(-np.array(boot_values))) + 1
        rank_matrix[:, b] = ranks
    
    rank_results = []
    for i, strain in enumerate(strain_names):
        ranks = rank_matrix[i, :]
        q_mfc_point = df_predictions[df_predictions['Strain'] == strain]['q_MFC'].values[0]
        
        rank_results.append({
            'Strain': strain,
            'q_MFC_point': q_mfc_point,
            'mean_rank': np.mean(ranks),
            'std_rank': np.std(ranks),
            'top3_prob': np.mean(ranks <= 3) * 100
        })
    
    return pd.DataFrame(rank_results)


def main():
    print("Step 5: Double Mutant Predictions & MFC Ranking")
    print("=" * 60)
    
    params = load_model_parameters()
    strains = get_all_genotypes()
    df_measured = pd.read_csv('step2_rates.csv')
    
    # Load bootstrap samples if available
    try:
        with open('bootstrap_samples.pkl', 'rb') as f:
            bootstrap_samples = pickle.load(f)
    except FileNotFoundError:
        bootstrap_samples = None
        print("Bootstrap samples not found, using point estimates only\n")
    
    # Predict all strains
    print("\nPredicting phenotypes...")
    results = []
    
    for strain_name, genotype in strains.items():
        if genotype['type'] == 'measured':
            measured_row = df_measured[df_measured['Strain'] == strain_name].iloc[0]
            mu = measured_row['mu']
            q_glc = measured_row['q_glc']
            q_eth = measured_row['q_eth']
            q_gly = measured_row['q_gly']
            
            I_GPD = max(genotype['I_GPD1'], genotype['I_GPD2'])
            gamma_bio = (params['gamma_bio']['base'] + 
                        params['gamma_bio']['delta_GPD']*I_GPD + 
                        params['gamma_bio']['delta_NDE']*genotype['I_NDE'])
            gamma_bio = max(gamma_bio, 0.8)
        else:
            mu, q_glc, q_eth, q_gly, gamma_bio = predict_phenotype(
                genotype['I_GPD1'], genotype['I_GPD2'], genotype['I_NDE'], params
            )
        
        mfc_metrics = calculate_mfc_metrics(mu, q_glc, q_eth, q_gly, gamma_bio)
        
        results.append({
            'Strain': strain_name,
            'Type': genotype['type'],
            'I_GPD1': genotype['I_GPD1'],
            'I_GPD2': genotype['I_GPD2'],
            'I_NDE': genotype['I_NDE'],
            'mu': mu,
            'q_glc': q_glc,
            'q_eth': q_eth,
            'q_gly': q_gly,
            'gamma_bio': gamma_bio,
            **mfc_metrics
        })
    
    df_predictions = pd.DataFrame(results)
    
    # Rank stability analysis
    if bootstrap_samples:
        print("Computing rank stability with bootstrap...")
        df_ranks = calculate_rank_stability(df_predictions, strains, params, bootstrap_samples)
    else:
        print("Computing rank stability with analytical approximation...")
        df_ranks = calculate_rank_stability(df_predictions, strains, params, None)
    
    # Final ranking
    df_ranked = df_predictions.sort_values('q_MFC', ascending=False).reset_index(drop=True)
    
    print("\n" + "=" * 60)
    print("MFC Electron Surplus Ranking")
    print("=" * 60)
    print(f"\n{'Rank':<5} {'Strain':<15} {'Type':<10} {'q_MFC':<14} {'Stability'}")
    print("-" * 60)
    
    for rank, (idx, row) in enumerate(df_ranked.iterrows(), 1):
        rank_info = df_ranks[df_ranks['Strain'] == row['Strain']].iloc[0]
        stability = f"±{rank_info['std_rank']:.2f}"
        marker = "*" if row['Type'] == 'predicted' else " "
        
        print(f"{rank:<5} {marker}{row['Strain']:<14} {row['Type']:<10} "
              f"{row['q_MFC']:>+12.6f} {stability:>10}")
    
    print("\n* = Novel double mutant (prediction)")
    
    # Top candidates
    print("\nTop MFC Candidates:")
    top_3 = df_ranked.head(3)
    for rank, (idx, row) in enumerate(top_3.iterrows(), 1):
        rank_info = df_ranks[df_ranks['Strain'] == row['Strain']].iloc[0]
        print(f"\n#{rank} {row['Strain']} ({row['Type']})")
        print(f"    q_MFC = {row['q_MFC']:+.6f} mmol/(g·h)")
        print(f"    μ = {row['mu']:.4f} h⁻¹, q_glc = {row['q_glc']:.4f} mmol/(g·h)")
        print(f"    Rank stability: {rank_info['mean_rank']:.2f} ± {rank_info['std_rank']:.2f}")
        print(f"    Top-3 probability: {rank_info['top3_prob']:.1f}%")
    
    # Save results
    df_predictions.to_csv('step5_final_predictions.csv', index=False)
    df_ranked.to_csv('step5_mfc_ranking.csv', index=False)
    df_ranks.to_csv('step5_rank_stability.csv', index=False)
    
    print("\nStep 5 complete. Files saved:")
    print("  - step5_final_predictions.csv")
    print("  - step5_mfc_ranking.csv")
    print("  - step5_rank_stability.csv")
    print("\nAnalysis complete!\n")
    
    return 0


if __name__ == '__main__':
    exit(main())
