import json

print("Parsing testing.ipynb...")
with open(r'c:\Users\Dell\Desktop\DA6701\ass2\maybe\testing.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

new_cells = []
for cell in nb['cells']:
    # We copy cells up to the start of section 7 split
    if cell['cell_type'] == 'markdown' and 'Time-Based Train / Test Split' in ''.join(cell['source']):
        break
    new_cells.append(cell)

split_markdown = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## ✂️ Train / Validation / Holdout Split\n",
        "\n",
        "Following the assignment instructions:\n",
        "- **Train**: Jan 2020 - Dec 2024\n",
        "- **Validation (Test)**: Jan 2025 - Sep 2025 (used to tune/evaluate model)\n",
        "- **Holdout (Forward Test)**: Oct 2025 - Dec 2025 (separately preserved for actual 3-month backtest)"
    ]
}

split_code = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "TRAIN_END = '2025-01-01'\n",
        "VAL_END = '2025-10-01'\n",
        "\n",
        "train_df = df[df['date'] < TRAIN_END].copy().reset_index(drop=True)\n",
        "val_df = df[(df['date'] >= TRAIN_END) & (df['date'] < VAL_END)].copy().reset_index(drop=True)\n",
        "holdout_df = df[df['date'] >= VAL_END].copy().reset_index(drop=True)\n",
        "\n",
        "X_tr_raw = train_df[ALL_POOL].copy()\n",
        "y_tr = train_df['target'].copy()\n",
        "X_va_raw = val_df[ALL_POOL].copy()\n",
        "y_va = val_df['target'].copy()\n",
        "X_ho_raw = holdout_df[ALL_POOL].copy()\n",
        "y_ho = holdout_df['target'].copy()\n",
        "\n",
        "print(f\"Train   : {len(train_df):,} rows ({train_df['date'].min().date()} to {train_df['date'].max().date()})\")\n",
        "print(f\"Val     : {len(val_df):,} rows ({val_df['date'].min().date()} to {val_df['date'].max().date()})\")\n",
        "print(f\"Holdout : {len(holdout_df):,} rows ({holdout_df['date'].min().date()} to {holdout_df['date'].max().date()})\")\n"
    ]
}

preprocess_cell = None
for cell in nb['cells']:
    if cell['cell_type'] == 'code' and 'def preprocess(' in ''.join(cell['source']):
        lines = cell['source']
        cut_idx = len(lines)
        for i, line in enumerate(lines):
            if '# ── Fit global' in line:
                cut_idx = i
                break
        cell['source'] = lines[:cut_idx]
        preprocess_cell = cell
        break

run_preprocess_code = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "print('Fitting preprocessing to train set & applying to validation / holdout...')\n",
        "X_tr_s, X_va_s, X_ho_s, FINAL_FEATS, ARTIFACTS = preprocess(\n",
        "    X_tr_raw, y_tr, X_va_raw, X_test=X_ho_raw, top_n=40, n_inter=8)\n",
        "\n",
        "print('Preprocessing completed.')\n",
        "print(f'Train features shape: {X_tr_s.shape}')\n",
        "print(f'Val features shape  : {X_va_s.shape}')\n",
        "print(f'Holdout features app: {X_ho_s.shape}')\n"
    ]
}

xgb_train_code = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "import xgboost as xgb\n",
        "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay\n",
        "import matplotlib.pyplot as plt\n",
        "import seaborn as sns\n",
        "\n",
        "print('Training XGBoost...')\n",
        "model_xgb = xgb.XGBClassifier(\n",
        "    n_estimators=800,\n",
        "    learning_rate=0.01,\n",
        "    max_depth=5,\n",
        "    subsample=0.8,\n",
        "    colsample_bytree=0.8,\n",
        "    eval_metric='logloss',\n",
        "    early_stopping_rounds=50,\n",
        "    random_state=42\n",
        ")\n",
        "\n",
        "model_xgb.fit(\n",
        "    X_tr_s, y_tr,\n",
        "    eval_set=[(X_va_s, y_va)],\n",
        "    verbose=50\n",
        ")\n"
    ]
}

xgb_eval_code = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "y_va_pred = model_xgb.predict(X_va_s)\n",
        "y_va_prob = model_xgb.predict_proba(X_va_s)[:, 1]\n",
        "\n",
        "acc = accuracy_score(y_va, y_va_pred)\n",
        "print(f'Validation Accuracy: {acc:.4f}\\n')\n",
        "print('Classification Report (Validation):')\n",
        "print(classification_report(y_va, y_va_pred))\n",
        "\n",
        "fig, axes = plt.subplots(1, 2, figsize=(14, 6))\n",
        "cm = confusion_matrix(y_va, y_va_pred)\n",
        "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],\n",
        "            xticklabels=['Pred Short', 'Pred Long'],\n",
        "            yticklabels=['Actual Short', 'Actual Long'])\n",
        "axes[0].set_title('Confusion Matrix (Validation Test Set)')\n",
        "axes[0].set_xlabel('Predicted'); axes[0].set_ylabel('Actual')\n",
        "\n",
        "RocCurveDisplay.from_predictions(y_va, y_va_prob, ax=axes[1])\n",
        "axes[1].plot([0,1],[0,1],'k--')\n",
        "axes[1].set_title(f'ROC Curve (AUC={roc_auc_score(y_va, y_va_prob):.4f})')\n",
        "plt.tight_layout()\n",
        "plt.savefig('xgb_validation_eval.png')\n",
        "plt.show()\n"
    ]
}

new_cells.extend([
    split_markdown, 
    split_code, 
    preprocess_cell, 
    run_preprocess_code, 
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## 🚀 XGBoost Training & Evaluation"]
    },
    xgb_train_code, 
    xgb_eval_code
])

nb['cells'] = new_cells

out_path = r'c:\Users\Dell\Desktop\DA6701\ass2\maybe\xgboost_baseline.ipynb'
print(f"Writing to {out_path}")
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Done! 🎉")
