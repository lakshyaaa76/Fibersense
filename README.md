# 📡 Fibersense – OTDR Fault Detection & Localization Dashboard

**Fibersense** is an end-to-end machine learning system for **optical fiber fault detection and analysis** using OTDR (Optical Time Domain Reflectometer) trace data.  

It combines multiple ML models with an interactive Streamlit dashboard to perform:
- ✅ Binary fault detection  
- 🎯 OTDR pattern classification  
- 📍 Relative fault localization  
- 📊 Loss and reflectance estimation  

> ⚠️ **Note:** The system is designed for **analysis and decision support**, not as a replacement for physical OTDR instruments.

---

## 🚀 Key Features

### Binary Fault Detection
- Neural network classifier with a manually tuned operating threshold (0.393)
- Optimized to prioritize fault recall while maintaining precision

### OTDR Pattern Classification
- Multiclass deep learning model to identify recurring OTDR trace morphologies
- Patterns are data-driven (Pattern A–F), not assumed physical fault types

### Fault Localization (Regression)
- XGBoost regressor estimates **relative fault position** along the OTDR trace
- Output is a normalized index (e.g., p9 ≈ 9% of trace length)

### Loss & Reflectance Estimation
- Separate regression models for signal loss and reflectance
- Lightweight models optimized for fast inference

### Interactive Streamlit Dashboard
- 📄 CSV upload, single-sample input, or synthetic trace generation
- 🔍 Batch processing with per-trace drill-down
- 📈 Interactive Plotly visualizations (2D, 3D, and comparison views)
- 💾 Exportable CSV results

---

## 📊 Dashboard Workflow

1. **Models and scalers are auto-loaded at startup**
2. **User selects an input mode:**
   - 📄 Upload CSV (batch processing)
   - ✏️ Single sample form (manual entry)
   - 🎲 Auto-generated synthetic trace (demo)
3. **Binary fault detection runs on all traces**
4. **If a fault is detected:**
   - Pattern classification
   - Position, loss, and reflectance regression
5. **Results are displayed as:**
   - Summary table (batch view)
   - Detailed trace visualization (selected row)
   - Interactive 2D/3D charts with fault highlighting
   - Research-style analytical report
6. **Results can be exported as CSV**

---

## 📁 Project Structure

```
fibersense/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # This file
└── models/                         # Trained ML models directory
    ├── binary_model.h5            # Binary fault detection model
    ├── multiclass_model.h5        # Pattern classification model
    ├── multiclass_label_encoder.pkl
    ├── position_xgb_model.pkl     # Position regression model
    ├── loss_model.pkl             # Loss regression model
    ├── reflectance_model.pkl      # Reflectance regression model
    └── scaler.pkl                 # Feature scaler
```

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Navigate to Project Directory
```bash
cd fibersense
```

### Step 2: Create a Virtual Environment
```bash
python -m venv venv
```

### Step 3: Activate Virtual Environment

**On macOS/Linux:**
```bash
source venv/bin/activate
```

**On Windows:**
```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies
```bash
pip install -r requirements.txt
```

This will install:
- `streamlit` - Web dashboard framework
- `pandas`, `numpy` - Data processing
- `tensorflow` - Deep learning models
- `xgboost` - Gradient boosting models
- `scikit-learn`, `joblib` - Model utilities
- `plotly` - Interactive visualizations

### Step 5: Verify Models Directory
Ensure all model files are present in the `models/` directory:
- `binary_model.h5`
- `multiclass_model.h5`
- `multiclass_label_encoder.pkl`
- `position_xgb_model.pkl`
- `loss_model.pkl`
- `reflectance_model.pkl`
- `scaler.pkl`

---

## ▶️ How to Run the Application

### Start the Streamlit Server
```bash
streamlit run app.py
```

The application will automatically:
1. Load all ML models from the `models/` directory
2. Start a local web server
3. Open in your default web browser at `http://localhost:8501`

If the browser doesn't open automatically, you can manually navigate to the URL shown in the terminal.

### Stop the Application
Press `Ctrl+C` in the terminal to stop the server.

---

## 📋 CSV File Format Requirements

### Required Columns
The CSV file must contain **exactly 31 columns** with the following names:

| Column Name | Description | Data Type | Range |
|------------|-------------|-----------|-------|
| `SNR` | Signal-to-Noise Ratio | Float | 0.0 - 40.0 |
| `P1` | Position 1 amplitude value | Float | 0.0 - 1.0 |
| `P2` | Position 2 amplitude value | Float | 0.0 - 1.0 |
| `P3` | Position 3 amplitude value | Float | 0.0 - 1.0 |
| ... | ... | ... | ... |
| `P30` | Position 30 amplitude value | Float | 0.0 - 1.0 |

### Column Order
The columns **must** be in this exact order:
```
SNR, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15, P16, P17, P18, P19, P20, P21, P22, P23, P24, P25, P26, P27, P28, P29, P30
```

### Example CSV Format
```csv
SNR,P1,P2,P3,P4,P5,P6,P7,P8,P9,P10,P11,P12,P13,P14,P15,P16,P17,P18,P19,P20,P21,P22,P23,P24,P25,P26,P27,P28,P29,P30
12.5,0.32,0.31,0.29,0.33,0.28,0.30,0.27,0.31,0.29,0.32,0.30,0.28,0.31,0.29,0.33,0.30,0.28,0.32,0.29,0.31,0.30,0.28,0.32,0.29,0.31,0.30,0.28,0.32,0.29,0.31
15.2,0.45,0.44,0.43,0.46,0.42,0.44,0.41,0.45,0.43,0.46,0.44,0.42,0.45,0.43,0.46,0.44,0.42,0.45,0.43,0.46,0.44,0.42,0.45,0.43,0.46,0.44,0.42,0.45,0.43,0.46
```

### CSV Upload Instructions
1. Click on **"📄 Upload CSV"** in the sidebar
2. Click **"Browse files"** or drag and drop your CSV file
3. The application will validate the file format
4. If valid, click **"🚀 Run Analysis"** to process all rows

### Notes
- ✅ **Header row required**: The CSV must have column names in the first row
- ✅ **Multiple rows supported**: You can upload multiple traces for batch processing
- ✅ **Missing columns**: The app will show a warning if required columns are missing
- ⚠️ **Data validation**: Ensure SNR values are between 0-40 and P1-P30 values are between 0-1

---

## 📦 Models Used

| Task | Model | Notes |
|---|---|---|
| Binary fault detection | TensorFlow (Dense NN) | Threshold = **0.393** |
| Pattern classification | TensorFlow (Multiclass NN) | Data-driven patterns |
| Position regression | XGBoost | Best trade-off: size vs accuracy |
| Loss regression | XGBoost | Moderate error due to label noise |
| Reflectance regression | XGBoost | High R², stable predictions |

---

## 📈 Model Performance (Offline Validation)

### Binary Fault Detection
- **Accuracy:** ~0.91
- **Precision:** ~0.93
- **Recall:** ~0.94
- **ROC-AUC:** ~0.97

### Multiclass Pattern Classification
- **Accuracy:** ~0.93
- **Macro-F1:** ~0.94

### Regression Models
- **Position:** MAE ≈ 0.013, R² ≈ 0.73  
- **Loss:** MAE ≈ 0.07, R² ≈ 0.82  
- **Reflectance:** MAE ≈ 0.014, R² ≈ 0.94  

> 📌 **Note:** Metrics shown in the dashboard are **precomputed from validation data**, not from live inputs.

---

## ⚠️ Important Notes & Assumptions

- **Fault position is relative**, not a physical distance (meters/km)
- OTDR "patterns" are learned signal morphologies, not guaranteed fault types
- The system is intended for **analysis assistance**, not autonomous decision-making
- Synthetic traces are clearly labeled and used only for demonstration
- Models are pre-trained and loaded at startup; no retraining during runtime

---

## 🐛 Troubleshooting

### Common Issues

**Issue: Models not loading**
- ✅ Verify all model files exist in the `models/` directory
- ✅ Check file permissions

**Issue: CSV upload fails**
- ✅ Ensure CSV has exactly 31 columns with correct names
- ✅ Check that header row matches required format
- ✅ Verify no missing values in data rows

**Issue: Application won't start**
- ✅ Activate virtual environment before running
- ✅ Ensure all dependencies are installed: `pip install -r requirements.txt`
- ✅ Check Python version: `python --version` (should be 3.8+)

**Issue: Port 8501 already in use**
- ✅ Stop other Streamlit instances
- ✅ Use a different port: `streamlit run app.py --server.port 8502`

---

## 📝 License & Disclaimer

This software is provided for research and analysis purposes only. Results should be validated with physical OTDR equipment for critical applications.

---

## 👥 Support

For issues or questions, please refer to the project documentation or contact the development team.
