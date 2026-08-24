# Vietnam Housing Price Predictor - Intelligent System

An end-to-end intelligent system utilizing **Random Forest Regressor** to predict real estate prices in Vietnam based on physical dimensions, architectural specs, and location features. Developed for the **Intelligent System Development** course at PTIT.

*   **Live Demo (Vercel):** [https://assign1-lyart.vercel.app](https://assign1-lyart.vercel.app)
*   **Student:** Bùi Nguyễn Thái An (B23DCCE001)
*   **Instructor:** PGS. TS. Đinh Quê Trân

---

## 📁 Project Structure

```text
Assign1/
├── api/
│   ├── index.py                 # Backend API (Flask Serverless Endpoint)
│   ├── model_data.pkl.gz        # Trained Random Forest model (Gzip Compressed)
│   └── categories.json          # Extracted metadata categories for Frontend UI
├── templates/
│   └── index.html               # Frontend Web Interface (Premium Glassmorphism Dark Theme)
├── requirements.txt             # Python dependencies for deployment (Vercel)
├── vercel.json                  # Routing configurations for Vercel Serverless hosting
├── .gitignore                   # Excludes virtual environments and raw datasets from Git
├── .venv/                       # Local Python virtual environment (ignored by Git)
├── vietnam_housing_dataset.csv  # Raw training dataset (ignored by Git)
├── train_and_save.py            # Preprocessing and model training script
├── run_app.bat                  # One-click local launcher for Windows
├── Assignment_01_Vietnam_Housing1.ipynb # Core research & training notebook
└── technical_report_vietnam_housing.md  # Academic Technical Report (14 sections)
```

---

## 🚀 How to Run the System

### Option 1: One-Click Local Launcher (Windows)
Double-click the **`run_app.bat`** script in the project root. This script will automatically:
1. Detect and activate the local virtual environment (`.venv`).
2. Install the necessary Python packages (`flask`, `pandas`, `numpy`, `scikit-learn`).
3. Train the machine learning model and output serialized files to the `/api` directory.
4. Launch the Flask backend server.
5. Automatically open the Web UI in your default browser at `http://127.0.0.1:5000`.

### Option 2: Manual Local Setup (Multi-platform)
If you are on macOS/Linux or prefer the command line, run the following commands:

1. **Activate virtual environment & Install dependencies:**
   ```bash
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   
   pip install -r requirements.txt
   ```
2. **Train and serialize the model:**
   ```bash
   python train_and_save.py
   ```
   *This saves `model_data.pkl.gz` and `categories.json` inside the `api/` folder.*
   
3. **Start the Flask backend:**
   ```bash
   python api/index.py
   ```
4. **Open in browser:** Navigate to `http://127.0.0.1:5000`.

### Option 3: Direct Cloud Access (No Setup Required)
Open [https://assign1-lyart.vercel.app](https://assign1-lyart.vercel.app) in any browser (computer, phone, or tablet) to interact with the system 24/7.

---

## 📊 Prediction Pipeline (Philosophy of Slide 01)
The application implements the complete processing flow of an Intelligent System:
1.  **Raw Input**: User enters property characteristics (Area, Frontage, access road, direction, floors, city, legal status, etc.) via the HTML form.
2.  **Representation**: Categorical variables are transformed using the fitted `LabelEncoder` state; missing variables are imputed using training-set medians/modes. An 11-dimensional feature vector is generated.
3.  **Model Inference**: The processed vector is fed into the loaded **Random Forest Regressor** (100 trees).
4.  **Decision Output**: The predicted market value is returned in **Tỷ VNĐ** and animated on the screen.

---

## 🎓 Academic Deliverables Checklist

As required by the assignment guidelines (Section 24 - Deliverables), the following outputs have been completed:

1.  **Jupyter Notebook**: [Assignment_01_Vietnam_Housing1.ipynb](Assignment_01_Vietnam_Housing1.ipynb) contains exploratory data analysis, baseline validation, model comparison, hyperparameter optimization, and feature importance analyses.
2.  **Dataset Information**: Sourced from raw real estate listings in Vietnam, comprising 30,229 entries and 11 features (saved locally as `vietnam_housing_dataset.csv`).
3.  **Technical Report**: [technical_report_vietnam_housing.md](technical_report_vietnam_housing.md) contains the detailed 14-section writeup matching instructions.
4.  **System Architecture / Pipeline Diagram**: Embedded inside the web application frontend (SVG/CSS structure) and detailed in Section 3 of the Technical Report.
5.  **Experimental Comparison Table**: Documented in Section 15 of the Technical Report (showing MAE, MSE, RMSE, and $R^2$ scores for Baseline, Linear Regression, Decision Tree, Random Forest, and SVR).
6.  **Figures and Visualizations**: Embedded within the Jupyter notebook outputs and report.
7.  **Application Source Code**: Contained in the `api/` folder (Backend logic) and `templates/` folder (Frontend interface).
8.  **README Description**: This document.
