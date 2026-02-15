# 🏥 AI-Generated Synthetic Healthcare Data

A privacy-preserving synthetic healthcare data generation system using CTGAN (Conditional Tabular GAN). This project generates realistic synthetic patient records for research, testing, and education while maintaining patient privacy.

## 📋 Project Overview

This mini-project implements a complete pipeline for generating synthetic healthcare data:

- **Data Generation**: Create sample healthcare datasets with realistic patient demographics and vitals
- **Privacy-Preserving**: Train CTGAN models to generate synthetic data that preserves statistical properties without copying real patient records
- **Evaluation**: Comprehensive quality and privacy metrics including KS-tests, distribution comparisons, and membership inference analysis
- **Image GAN Add-on**: Optional DCGAN pipeline for grayscale medical-style imagery (X-ray/MRI mock-ups)
- **Interactive Interface**: Streamlit web application for easy data generation and analysis
- **Jupyter Demo**: Complete end-to-end workflow demonstration

## ✨ Features

- 🎯 CTGAN-based synthetic data generation
- 📊 Interactive Streamlit dashboard
- 🔒 Privacy evaluation metrics
- 📈 Statistical similarity analysis (KS-test, JS-divergence)
- 📓 Jupyter notebook demo
- 🧪 Comprehensive unit tests
- 🐳 Docker support
- 🚀 CI/CD pipeline

## 📁 Project Structure

```
.
├── data/                       # Data directory
│   ├── real.csv               # Original healthcare data
│   ├── real_processed.csv     # Preprocessed data
│   └── synthetic.csv          # Generated synthetic data
├── models/                     # Trained models
│   └── ctgan.pkl              # CTGAN model
├── notebooks/                  # Jupyter notebooks
│   └── demo.ipynb             # End-to-end demo
├── src/                        # Source code
│   ├── __init__.py
│   ├── preprocess.py          # Data preprocessing
│   ├── train.py               # CTGAN training
│   ├── generate.py            # Synthetic data generation
│   ├── evaluate.py            # Evaluation metrics
│   └── utils.py               # Utility functions
├── tests/                      # Unit tests
│   ├── test_preprocess.py
│   ├── test_generate.py
│   └── test_evaluate.py
├── reports/                    # Evaluation reports
│   ├── plots/                 # Visualization charts
│   ├── ks_results.json        # KS-test results
│   ├── js_results.json        # JS-divergence results
│   └── privacy_results.json   # Privacy metrics
├── scripts/                    # Utility scripts
│   └── generate_sample_real.py
├── app.py                      # Streamlit application
├── Dockerfile                  # Docker configuration
├── Makefile                    # Build automation
├── pyproject.toml             # Python dependencies
└── README.md                   # This file
```

## 🚀 Quick Start

### Option 1: Interactive Streamlit App

```bash
# Install dependencies
pip install -e .

# Run the Streamlit app
streamlit run app.py --server.port 5000
```

Then open your browser to `http://localhost:5000` and follow the tabs:
1. **Data**: Generate or upload healthcare data
2. **Train Model**: Train CTGAN on your data
3. **Generate Synthetic**: Create synthetic records
4. **Evaluation**: Analyze quality and privacy

### Option 2: Command Line Interface

```bash
# 1. Install dependencies
pip install -e .

# 2. Generate sample data
python scripts/generate_sample_real.py

# 3. Preprocess data
python -m src.preprocess --input data/real.csv --output data/real_processed.csv

# 4. Train CTGAN model
python -m src.train --data data/real_processed.csv --out models/ctgan.pkl --epochs 100

# 5. Generate synthetic data
python -m src.generate --model models/ctgan.pkl --n 100 --out data/synthetic.csv

# 6. Evaluate results
python -m src.evaluate --real data/real_processed.csv --synth data/synthetic.csv --out reports/
```

### Option 2b: Image GAN Pipeline (optional)

The image workflow is independent from the tabular CTGAN setup and requires PyTorch. Install the optional dependency set:

```bash
pip install -e .[image]
```

Then:

```bash
# 1. Generate toy grayscale images (acts as stand-in for medical scans)
python scripts/generate_sample_images.py --n 400 --size 64 --out data/images/real

# 2. Train a lightweight DCGAN
python -m src.image_gan train --data data/images/real --out models/image_gan --epochs 20

# 3. Generate synthetic images
python -m src.image_gan generate --model models/image_gan/image_gan.pt --out data/images/synthetic --n 32
```

Outputs:
- Training checkpoints/history in `models/image_gan/`
- Synthetic PNGs in `data/images/synthetic/`
- Progress grids in `models/image_gan/image_samples/`

### Option 3: Using Makefile

```bash
make install      # Install dependencies
make data         # Generate sample data
make preprocess   # Preprocess data
make train        # Train model (100 epochs)
make generate     # Generate synthetic data
make evaluate     # Run evaluation
make test         # Run unit tests
make image-data   # Create toy grayscale dataset
make image-train  # Train DCGAN (requires torch)
make image-gen    # Generate GAN images
```

### Option 4: Jupyter Notebook Demo

```bash
# Start Jupyter Lab
jupyter lab

# Open notebooks/demo.ipynb and run all cells
```

### Option 5: Docker

```bash
# Build Docker image
docker build -t synthetic-healthcare .

# Run container
docker run -it -p 5000:5000 synthetic-healthcare

# Or use Make
make docker-build
make docker-run
```

## 📊 Dataset Schema

The healthcare dataset includes the following fields:

| Field | Type | Description | Range |
|-------|------|-------------|-------|
| `patient_id` | string | Patient identifier (removed in processing) | P0000-P9999 |
| `age` | integer | Patient age | 18-90 |
| `gender` | categorical | Patient gender | Male, Female |
| `diagnosis` | categorical | Primary diagnosis | Diabetes, Hypertension, Healthy, COPD |
| `sbp` | integer | Systolic blood pressure | 90-200 mmHg |
| `dbp` | integer | Diastolic blood pressure | 50-120 mmHg |
| `glucose` | float | Blood glucose level | 60-400 mg/dL |
| `heart_rate` | integer | Heart rate | 50-130 bpm |
| `length_of_stay` | integer | Hospital stay duration | 0-30 days |

## 🔍 Evaluation Metrics

### Statistical Similarity
- **KS-Test**: Kolmogorov-Smirnov test for numeric features (p-value > 0.05 indicates similar distributions)
- **JS-Divergence**: Jensen-Shannon divergence for categorical features (< 0.1 indicates similarity)

### Privacy Metrics
- **Exact Match Count**: Number of synthetic records identical to real records (0 is ideal)
- **Membership Inference**: AUC score for distinguishing training vs holdout data (≤ 0.6 is good)

## 🧪 Running Tests

```bash
# Run all tests
pytest -v tests/

# Run specific test file
pytest tests/test_preprocess.py

# Run with coverage
pytest --cov=src tests/
```

## 📝 Usage Examples

### Customize Training Parameters

```python
from src.train import train_ctgan
import pandas as pd

df = pd.read_csv('data/real_processed.csv')
model = train_ctgan(df, 'models/custom_model.pkl', epochs=500)
```

### Generate Different Sample Sizes

```python
from src.generate import generate

# Generate 500 synthetic records
generate('models/ctgan.pkl', n_samples=500, out_csv='data/synthetic_500.csv')
```

### Image GAN Usage

```python
from src.image_gan import TrainConfig, train_gan, generate_images

config = TrainConfig(data_dir="data/images/real", output_dir="models/image_gan", epochs=5)
train_gan(config)
generate_images("models/image_gan/image_gan.pt", "data/images/synthetic", num_images=10)
```

### Custom Data Analysis

```python
from src.evaluate import compare_distributions, privacy_checks
import pandas as pd

real = pd.read_csv('data/real_processed.csv')
synth = pd.read_csv('data/synthetic.csv')

# Run evaluations
dist_results = compare_distributions(real, synth, 'reports')
privacy_results = privacy_checks(real, synth, 'reports')
```

## 🎓 Educational Use

This project is designed for:
- **Students**: Learning about synthetic data generation and GANs
- **Researchers**: Testing algorithms without real patient data
- **Educators**: Teaching privacy-preserving machine learning
- **Developers**: Building healthcare applications with test data

## 📚 Dependencies

- Python 3.9+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- scipy
- sdv (Synthetic Data Vault)
- joblib
- streamlit
- jupyterlab
- pytest

## 🔧 Configuration

Training parameters can be adjusted in the command line or Streamlit interface:

- **Epochs**: 50-100 for demo, 300-500 for production
- **Sample Size**: 50-1000+ records
- **Preprocessing**: Customize outlier handling and feature engineering

## 🐛 Troubleshooting

### Training takes too long
- Reduce epochs (try 50 for testing)
- Use smaller dataset
- Training time is ~1-2 minutes per 100 epochs on CPU

### Memory issues
- Reduce batch size in CTGAN configuration
- Use smaller dataset
- Close other applications

### Dependencies not installing
```bash
pip install --upgrade pip
pip install -e . --no-cache-dir
```

## 📄 License

This project is for educational purposes. Sample data is synthetic and does not contain real patient information.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests: `pytest tests/`
5. Submit a pull request

## 📧 Contact

For questions or issues, please open a GitHub issue.

## 🎯 Acceptance Criteria

- ✅ Generate 100 synthetic records matching schema
- ✅ No exact row matches between real and synthetic data
- ✅ KS-test results available in `reports/ks_results.json`
- ✅ Visualization plots in `reports/plots/`
- ✅ All unit tests pass
- ✅ Notebook runs end-to-end
- ✅ Streamlit app functional

## 🚀 Future Enhancements

- [ ] Support for time-series healthcare data
- [ ] Additional synthetic data models (TVAE, Gaussian Copula)
- [ ] Differential privacy guarantees
- [ ] Advanced privacy metrics (k-anonymity, l-diversity)
- [ ] API endpoint for synthetic data generation
- [ ] Multi-table relational data synthesis

---

**Note**: This is a demonstration project using synthetic data. Always consult with medical and privacy experts before using synthetic data in production healthcare applications.
