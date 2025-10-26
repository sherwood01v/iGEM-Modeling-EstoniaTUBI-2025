# Estonia TUIB iGEM 2025

This repository contains two complementary models for engineering microbial strains with enhanced power output in microbial fuel cells (MFCs):

1. **DDRB Model** (`ddrb/`): Data-Driven Redox-Budget model for predicting metabolic fluxes
2. **MFC Model** (`mfc/`): Mechanistic model for predicting power output in microbial fuel cells

## Project Structure

```
.
├── ddrb/                   # Data-Driven Regulatory-Biophysical Model
│   ├── data_loading.py     # Data preprocessing and validation
│   ├── rate_calculation.py # Metabolic rate calculations
│   ├── predict.py          # Flux predictions
│   └── ...                 # Additional DDRB components
│
└── mfc/                    # Microbial Fuel Cell Model
    ├── power_output.py     # Power prediction model
    └── ...                 # Additional MFC components
```

## DDRB Model

The DDRB model integrates experimental data with regulatory and biophysical constraints to predict metabolic fluxes in engineered strains.

### Key Features
- Data-driven approach with mechanistic constraints
- Bootstrap-based uncertainty quantification
- Comprehensive validation against experimental data
- Support for multiple genetic modifications

### Usage
```bash
python data_loading.py
python rate_calculation.py
python gamma_bio_model_fit.py
python genetic_perturbation_model.py
python predict.py
```

## MFC Model

The MFC model predicts power output based on strain-specific metabolic fluxes, incorporating biofilm dynamics and electrochemical principles.

### Key Features
- Mechanistic biofilm formation model
- Integration with DDRB metabolic predictions
- Two-parameter calibration against experimental data
- Uncertainty quantification (±30% confidence intervals)
- Comprehensive visualization tools

### Usage
```bash
cd mfc
python power_output.py
```

## Installation

1. Clone the repository:
```bash
git clone [repository-url]
cd [repository-name]
```

2. Create and activate a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dependencies

- Python ≥ 3.8
- NumPy ≥ 1.21.0
- Pandas ≥ 1.3.0
- SciPy ≥ 1.7.0
- Matplotlib ≥ 3.4.0
- Scikit-learn ≥ 1.0.0
- Seaborn ≥ 0.11.0

## Data Requirements

### DDRB Model
- `biomass_gDW_L.csv`: Biomass measurements
- `glucose_mM.csv`: Glucose concentrations
- `ethanol_mM.csv`: Ethanol concentrations
- `glycerol_mM.csv`: Glycerol concentrations

### MFC Model
- `step5_mfc_ranking.csv`: Strain predictions from DDRB model

## Model Integration

The two models work together in a pipeline:
1. DDRB model predicts metabolic fluxes for different genetic modifications
2. MFC model uses these fluxes to predict power output
3. Results guide strain engineering decisions

## Authors

Estonia TUIB iGEM 2025 Team

## Citation

If you use these models in your research, please cite:

```bibtex
@article{estonia_igem_2025,
  title={Integrated Modeling Framework for Engineering Enhanced MFC Strains},
  author={Estonia TUIB iGEM 2025 Team},
  year={2025}
}
```
