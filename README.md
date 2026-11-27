# European SME Bankruptcy Early-Warning Decision-Support Tool

This project implements the software requirements for a Python-based machine-learning early-warning application using the official Drotár et al. (2019) Slovak SME financial-ratio dataset (Mendeley Data Version 2, DOI: 10.17632/j89csb932y.2).

## Implemented requirements
- Real secondary European SME data (Slovak SMEs)
- 21 financial ratios across three preceding years = 63 predictors
- Missing-value treatment with training-set median imputation
- Severe class-imbalance treatment
- Logistic Regression, Random Forest and Gradient Boosting comparison
- Accuracy, Precision, Recall, F1 and ROC-AUC evaluation
- Best-model selection by ROC-AUC with F1 as secondary criterion
- Single-SME and batch prediction
- Clear decision-support bands plus separate model classification threshold
- Model-agnostic factor-level plain-language interpretation
- Targeted managerial review prompts for liquidity, working capital, costs, debt and cash-flow-related factors
- Dataset/class-distribution view and methodology/pipeline view
- Diagnostic/professional-advice scope disclaimer

## Run
From the project folder:

```powershell
pip install -r requirements.txt
python download_data.py
python train_model.py
python -m streamlit run app.py
```

`download_data.py` prepares the official CSV files already stored in `data/`; it does not require internet access.

## Important scope statement
The source data are Slovak SMEs. Results should not be described as representative of all European SMEs without external validation. The application is a research early-warning prototype, not legal, accounting, lending, investment or financial advice.
