# Credit Fraud & Spend Intelligence

**What behavioral and demographic patterns predict high spending, and do fraudulent transactions mimic those same patterns or have clearly different signatures?**

An end-to-end machine learning project that answers that question through leakage-free feature engineering, rolling z-score anomaly detection, gradient boosting models, deep learning baselines, Optuna hyperparameter optimization, and SHAP-based interpretability. Approximately 1.3 million credit card transactions are analyzed to model spending patterns and detect fraud with production-ready code.

Dataset sourced from Kaggle: ["Credit Card Transactions Dataset"](https://www.kaggle.com/datasets/priyamchoksi/credit-card-transactions-dataset) by priyamchoksi.

---

## Dataset Overview

### Data Description

The dataset contains 1,296,675 credit card transactions from 983 cards, spanning January 2019 to June 2020. Each transaction record includes:

**Transaction Details:**
- Transaction timestamp and date
- Transaction amount (ranging from $1 to about $29,000)
- Merchant category (14 categories, e.g. grocery_pos, shopping_net, gas_transport, entertainment)
- Fraud label (binary: is_fraud)

**Cardholder Information:**
- Demographics: age, gender, occupation
- Location: city, state, zip code, population
- Date of birth

**Geographic Data:**
- Cardholder coordinates (lat, long)
- Merchant coordinates (merch_lat, merch_long)
- Distance calculations between cardholder and merchant locations

### Class Distribution

![Fraud vs Legitimate](plots/fraud_rate.png)

The dataset exhibits severe class imbalance typical of fraud detection scenarios:
- **Legitimate transactions:** 1,289,193 (99.42%)
- **Fraudulent transactions:** 7,482 (0.58%)

This 172:1 imbalance ratio necessitates specialized handling through techniques like scale_pos_weight optimization rather than naive classification approaches.

---

## Exploratory Data Analysis

### Transaction Amount Distribution

![Spend Distribution](plots/spend_distribution.png)

Transaction amounts exhibit a heavily right-skewed distribution:
- **Median transaction:** ~$48
- **Mean transaction:** ~$70
- **Majority of transactions:** Under $100 (82% of dataset)
- **Long tail:** Transactions above $500 represent less than 2% of total volume

The distribution shows distinct peaks around common price points ($5, $10, $25, $50), reflecting typical retail pricing strategies.

### Fraudulent Transaction Patterns

![Fraud vs Legitimate Spend](plots/fraud_vs_legit_spend.png)

Fraudulent transactions display a distinct spending pattern compared to legitimate transactions:
- **Small test transactions:** Peak near $0-$10 (card testing behavior)
- **Medium fraud:** Cluster around $300-$400 (below typical alert thresholds)
- **Large fraud:** Distributed across $700-$1,200 range
- **Avoidance pattern:** Noticeable dip around $100-$200, suggesting fraudsters avoid common price points that might trigger scrutiny

### Merchant Category Analysis

![Fraud by Category](plots/fraud_by_category.png)
![Spend by Category](plots/spend_by_category.png)

**Fraud Rate by Category:**
- **Highest risk:** shopping_net (1.75%), misc_net (1.45%), grocery_pos (1.42%)
- **Lowest risk:** health_fitness (0.15%), home (0.16%), food_dining (0.17%)
- **Key insight:** For shopping and misc, online (net) transactions have 2-5x the fraud rate of in-person (pos) ones (shopping_net 1.76% vs shopping_pos 0.72%; misc_net 1.45% vs misc_pos 0.31%). Grocery is the reverse: grocery_pos (1.41%) is ~5x riskier than grocery_net (0.29%)

**Average Spend by Category:**
- **Highest spend:** grocery_pos ($117), travel ($112), shopping_net ($88)
- **Lowest spend:** personal_care ($47), food_dining ($51), grocery_net ($54)
- **Volume leaders:** gas_transport (132K transactions), grocery_pos (124K), home (123K)

### Temporal Patterns

![Spend by Hour](plots/spend_by_hour.png)

Average transaction amount splits into two clear blocks by hour of day:
- **Higher-spending block:** 22:00-11:00 ($75-81 average), peaking at 22:00-02:00 (~$79-81)
- **Lower-spending block:** 12:00-21:00 ($61-64 average), dropping sharply at noon
- **Late night overlaps with fraud:** 22:00-03:00 is also when fraud is concentrated (~2.1% fraud rate vs ~0.12% at other hours), which partly explains the higher averages

The step changes at 12:00 and 22:00 are abrupt rather than gradual, so hour behaves more like a two-level switch than a smooth daily cycle.

---

## Predictive Models

### Spend Prediction Models

**Objective:** Predict the transaction amount (continuous regression task)

**Models Evaluated:**
1. **LightGBM Regressor** - Gradient boosting framework using tree-based learners
2. **XGBoost Regressor** - Optimized gradient boosting library
3. **MLP (Multi-Layer Perceptron)** - Feedforward neural network with PyTorch
4. **LSTM (Long Short-Term Memory)** - Recurrent neural network for sequential patterns

**Target Variable:** `amt` (transaction amount in dollars)

**Evaluation Metric:** RMSE (Root Mean Squared Error) - penalizes large prediction errors

**Key Features:** rolling_mean, rolling_std, category, hour, age, city_pop, and other demographic/transaction features

---

### Fraud Detection Model

**Objective:** Classify transactions as fraudulent or legitimate (binary classification task)

**Model Used:**
- **LightGBM Classifier** - Gradient boosting framework optimized for speed and performance

**Target Variable:** `is_fraud` (binary: 0 = legitimate, 1 = fraudulent)

**Evaluation Metric:** F1 Score - balances precision and recall, critical for imbalanced fraud detection

**Key Challenge:** Severe class imbalance (0.58% fraud rate) addressed through scale_pos_weight optimization

**Key Features:** category, hour, rolling_zscore (anomaly detection), age, and other demographic/transaction features

**Why Different Models for Each Task:**
- Spend prediction requires regression models that output continuous values
- Fraud detection requires classification models that output probability scores
- The rolling features are split to prevent target leakage: rolling_mean/rolling_std for spend, rolling_zscore for fraud

---

## Hyperparameter Optimization Strategy

### Methodology

Hyperparameter tuning was conducted using **Optuna**, an automatic hyperparameter optimization software framework, specifically employing the **Tree-structured Parzen Estimator (TPE)** sampler. TPE is a Bayesian optimization algorithm that models the probability distribution of good versus bad hyperparameters to efficiently explore the search space.

**Optimization Configuration:**
- **Sampler:** TPESampler (seed=42 for reproducibility)
- **Pruner:** MedianPruner (eliminates unpromising trials early)
- **Trials:** 50 iterations per model
- **Timeout:** 1 hour per study
- **Validation Strategy:** Fixed random seed (random_state=1) for train/validation splits across all trials to ensure fair comparison

### Search Space Design

The search spaces were designed to be broad enough to discover non-obvious configurations while respecting library constraints:

| Parameter | LightGBM Range | XGBoost Range | Rationale |
|-----------|----------------|---------------|-----------|
| `learning_rate` | 1e-3 to 0.1 (log) | 1e-3 to 0.1 (log) | Critical for convergence speed and final accuracy |
| `max_depth` | Unlimited (-1) or 3-20 | 3-15 | Controls model complexity; unlimited allowed to test defaults |
| `num_leaves` / `max_depth` | 15-255 | N/A | Primary complexity control for LightGBM |
| `min_child_samples` / `weight` | 10-200 / 1-200 | 10-200 / 1-200 | Prevents overfitting to noise |
| `subsample` / `colsample` | 0.5-1.0 | 0.5-1.0 | Introduces randomness to reduce variance |
| `reg_alpha` / `reg_lambda` | 1e-8 to 10.0 (log) | 1e-8 to 10.0 (log) | L1/L2 regularization strength |

### Key Optimization Insights

1. **Fixed-Seed Evaluation:** Unlike some studies that vary random seeds per trial, a single fixed seed was used for all trials. This isolates the effect of hyperparameters from data variance, ensuring that performance gains are due to better parameters, not luckier data splits.

2. **Early Stopping Integration:** All trials utilized early stopping (50 rounds) to prevent overfitting and reduce training time, allowing the optimizer to focus on generalization performance rather than raw training loss.

3. **Conditional Parameters:** For LightGBM, `max_depth` was implemented as a conditional parameter, allowing the optimizer to choose between "unlimited" depth (matching the library default) or a specific integer value. This ensured the search space included the baseline configuration for fair comparison.

4. **Diminishing Returns:** The optimization process revealed that for clean, structured tabular data, the marginal gain from extensive tuning is often minimal compared to the effort invested, particularly for robust algorithms like LightGBM.

---

## Key Results

### Spend Prediction (RMSE - lower is better)

| Model | Baseline | Optimized | Change |
|-------|----------|-----------|--------|
| LightGBM | 144.27 | 144.55 | -0.2% |
| XGBoost | 154.38 | 144.26 | +6.5% |
| MLP | 146.88 | 146.11 | +0.5% |
| LSTM | 167.42 | 167.50 | 0% |

### Fraud Detection (F1 Score - higher is better)

| Model | Baseline | Optimized | Change |
|-------|----------|-----------|--------|
| LightGBM | 0.31 | 0.79 | +155% |

Optimized fraud model: precision 0.85, recall 0.74 on the held-out set (1,501 fraud cases).

---

## Key Findings

1. **LightGBM Defaults Performed Well on This Dataset:** For this credit card transaction data, LightGBM baseline (144.27 RMSE) matched or slightly exceeded the optimized result (144.55 RMSE). This suggests that for similar structured tabular financial data, LightGBM defaults may provide a strong starting point with minimal tuning required.

2. **XGBoost Required Tuning to Reach Competitive Performance on This Dataset:** For this specific dataset, XGBoost baseline (154.38 RMSE) improved 6.5% through Optuna optimization (144.26 RMSE), bringing it to parity with LightGBM. This indicates that XGBoost may benefit from dataset-specific hyperparameter search, though results may vary across different data distributions.

3. **Class Imbalance Handling Is Critical for Fraud Detection:** Fraud detection improved 155% through optimized scale_pos_weight (0.31 to 0.79 F1), demonstrating that addressing class imbalance is more impactful than tree hyperparameter tuning for this task.

4. **Architecture Choice Matters More Than Hyperparameter Tuning for This Data:** Deep learning models (MLP, LSTM) underperformed tree models by 1-25% regardless of tuning on this tabular dataset, confirming that gradient boosting architectures are better suited for structured financial data than neural networks in this context.

5. **Fraud and Spend Share Top Features, But Use Them Differently:** Both models identify merchant category and transaction hour as top predictors. However, spend models use these to predict expected amounts, while fraud models use them to detect deviations from individual user norms.

6. **Fraud Results Depend on Having Seen the Customer Before:** F1 is 0.79 when the same customers appear in training and validation, but ~0.5 on customers the model has never seen. `job` acts largely as a customer identifier (see [Limitations](#limitations)).

7. **The Spend Model Is Only ~10% Better Than Guessing the Average:** RMSE 144 vs 160 for always predicting the mean amount. Its main value is the SHAP comparison with the fraud model.

---

## SHAP Feature Importance Analysis

### Spend Prediction - Top Features

![LGBM Spend SHAP Bar](analysis/plots/shap_lgbm_spend_bar.png)
![LGBM Spend SHAP Summary](analysis/plots/shap_lgbm_spend_summary.png)

SHAP values are computed on 5,000 random held-out (validation) transactions the model never trained on. Values are in dollars: the average amount each feature moves a prediction up or down.

**Top 4 Features:**

| Rank | Feature | Mean \|SHAP\| | What It Means (from the data) |
|------|---------|---------------|-------------------------------|
| 1 | category | $23.7 | Average predicted amount ranges from $50 (personal_care) to $115 (grocery_pos) |
| 2 | hour | $12.6 | 22:00-11:00 transactions average $75-81; 12:00-21:00 average $61-64 |
| 3 | age | $7.0 | Customers in their 30s-40s spend ~$74 on average vs ~$66-69 for 20s and 50+ |
| 4 | rolling_mean | $4.4 | A higher recent average for the card nudges the prediction up |

XGBoost gives the same top 3 (category, hour, age).

**Real Example (same card, held-out data):**

```
Transaction A: grocery_pos at 23:00, customer age 19
- Model prediction: $66.57   Actual: $42.64

Transaction B: personal_care at 14:00, same customer
- Model prediction: $37.30   Actual: $68.20

The model's prediction follows the context (grocery at night = higher, personal care
in the afternoon = lower), but individual amounts are noisy: here both actuals went
the other way. This is why spend RMSE is high (see Limitations).
```

### Fraud Detection - Top Features

![Fraud SHAP Bar](analysis/plots/shap_fraud_bar.png)
![Fraud SHAP Summary](analysis/plots/shap_fraud_summary.png)

SHAP values are computed on held-out (validation) transactions: all 1,501 fraud cases plus 3,499 random legitimate ones. Fraud is oversampled because a plain random sample of 5,000 would contain only ~30 fraud cases. Values are in log-odds (how strongly each feature pushes toward "fraud").

**Top 4 Features:**

| Rank | Feature | Mean \|SHAP\| | What It Means (from the data) |
|------|---------|---------------|-------------------------------|
| 1 | category | 2.11 | shopping_net (1.8%), misc_net (1.5%), grocery_pos (1.4%) have ~10x the fraud rate of home/food_dining/health_fitness (~0.15%) |
| 2 | hour | 2.03 | 22:00-03:00 has a ~2.1% fraud rate vs ~0.12% at other hours (~18x) |
| 3 | rolling_zscore | 1.14 | Transactions more than 3 std above the card's recent average are ~3x as likely to be fraud (1.5% vs 0.5%) |
| 4 | age | 1.05 | Customers 50+ have a higher fraud rate (~0.75%) than those in their 30s-40s (~0.45%) |

`job` ranks 5th (0.85). See Limitations for why this one should be read with caution.

**Real Example (same card, held-out data):**

```
Transaction A (Legitimate): shopping_net, $211.68 at 07:00
- rolling_zscore: 2.07 (large for this card, but not extreme)
- Fraud probability: ~0.0006% (not flagged)

Transaction B (Fraud): shopping_net, $977.16 at 22:00
- rolling_zscore: 3.49 (far above this card's recent spending)
- Fraud probability: 99.997% (flagged)

Same card, same category, both larger than usual. The fraud case stands out on
timing (22:00) and on how far it deviates from the card's own baseline.
```

---

## Answering the Core Question

### Do Fraudulent Transactions Mimic High-Spending Patterns?

**Partially, but with key differences.**

| Aspect | High-Spending Transactions | Fraudulent Transactions |
|--------|---------------------------|------------------------|
| **Top Features** | category, hour, age | category, hour, rolling_zscore, age |
| **What Drives Prediction** | Merchant type and time determine price ranges | Same features signal anomaly when unusual for the user |
| **Role of Historical Behavior** | rolling_mean predicts baseline spending | rolling_zscore detects deviation from baseline |
| **Overlap** | category and hour are top 2 for both | Same features, different interpretation |

### The Critical Difference

| Model Type | Question Being Asked | How Features Are Used |
|------------|---------------------|----------------------|
| **Spend** | How much will this user spend? | grocery_pos or travel late at night means a higher expected amount (~$115 vs ~$50 for personal_care) |
| **Fraud** | Is this transaction unusual for this user? | A shopping_net purchase at 22:00 that is far above the card's recent average is suspicious |

**Conclusion:** Fraudulent transactions often occur in the same categories and hours as legitimate high-value transactions (grocery_pos, shopping_net, late night). The distinguishing signal is not only WHERE or WHEN, but WHETHER the transaction deviates from that specific card's normal behavior, which is what rolling_zscore measures and why it ranks third for fraud. (It cannot be used for spend, because it is calculated from the amount being predicted.)

---

## Feature Engineering & Data Integrity

### Rolling Features Strategy

Three rolling features are computed per customer based on their past 7 transactions:

| Feature | Formula | Purpose | Task |
|---------|---------|---------|------|
| `rolling_mean` | avg(past 7 amounts) | Baseline spending level | Spend |
| `rolling_std` | std(past 7 amounts) | Spending consistency | Spend |
| `rolling_zscore` | (amt - mean) / std | Anomaly detection | Fraud |

**Critical Design Decision:** The `rolling_zscore` feature contains the target variable `amt` in its formula. Using it for spend prediction would cause target leakage. Therefore:
- **Spend models** use `rolling_mean` and `rolling_std` (safe predictors of amount)
- **Fraud models** use `rolling_zscore` (safe because target is binary `is_fraud`)

This split prevents leakage while maximizing signal for each task.

### Leakage Fixes & Impact

Three critical leakage issues were identified and corrected during development:

1. **Target Leakage:** `rolling_zscore` was initially used in spend models, which made RMSE look artificially low (98.5). The honest RMSE after removing it is 144.28. Fixed by restricting it to fraud detection only.
2. **Encoder Leakage:** LabelEncoders were fit on the full dataset. Fixed in the fraud model by fitting only on training data post-split. (The spend scripts still fit them on the full data; for LabelEncoder this only assigns integer codes to category names, so no target information leaks.)
3. **Scaler Leakage:** StandardScaler was fit before splitting. Fixed by fitting only on training data.

**Result:** Fraud F1 remained stable (~0.78-0.80 across reruns) because `rolling_zscore` does not leak the binary fraud target. Spend RMSE corrected to honest values, confirming the importance of rigorous validation.

### SHAP Analysis Corrections

A later audit of the SHAP pipeline found and fixed two problems. All SHAP plots and numbers in this README come from the corrected version.

1. **Unrepresentative sample:** SHAP originally explained the first 2,000 rows of the dataset. Because the data is sorted by card number, those rows came from only 2 customers (21 fraud cases), and they included rows the model had trained on. The analysis now reproduces each model's train/validation split and explains only held-out rows: 5,000 random rows for spend, and all 1,501 held-out fraud cases plus 3,499 random legitimate rows for fraud.
2. **Stale fraud model:** The saved fraud model had been trained on an earlier feature (`prophet_residual`) that was later replaced by `rolling_zscore`. Because SHAP passed data as a plain array, the new feature was silently fed into the old feature's slot. The fraud model was retrained on the current feature set (F1 0.79), it now saves its encoders alongside the model, and `shap_analysis.py` now raises an error if a saved model's features don't match the expected list.

The corrected rankings are close to the originals for spend (category, hour, age, rolling_mean). For fraud, `rolling_zscore` moved up to 3rd and `job` dropped from 3rd to 5th.

---

## Limitations

### 1. Fraud performance drops on customers the model has never seen

All headline results use a random row split, so the same card appears in both training and validation. `job` is almost unique per card (494 jobs across 983 cards, 202 of them held by a single card), so it can work as a customer ID. `analysis/customer_split_check.py` retrains the fraud model with a **customer-grouped split** (no card in both sets):

| Split | Uses `job` | F1 | Precision | Recall |
|-------|-----------|------|-----------|--------|
| Random rows (headline) | Yes | 0.79 | 0.85 | 0.74 |
| Random rows | No | 0.74 | 0.80 | 0.69 |
| Unseen customers | Yes | 0.37 | 0.38 | 0.37 |
| Unseen customers | No | 0.51 | 0.62 | 0.43 |

- With a random split, `job` helps (+0.05 F1) because the model recognises customers it has already seen.
- On unseen customers, `job` **hurts** (-0.13 F1): what it learned was customer-specific, not a general pattern.
- Even without `job`, F1 on unseen customers is 0.51, so other demographic features (age, city_pop, location) also let the model memorise customers.

The 0.79 F1 is realistic for scoring new transactions from **existing** customers. For brand-new customers, ~0.5 is the honest estimate. A single grouped split covers ~200 cards, so these numbers are noisy, and hyperparameters were tuned on the random split.

### 2. The spend model is only modestly better than a naive baseline

Always predicting the average amount gives an RMSE of 160.3 (the standard deviation of `amt`). The best spend models reach ~144.3, about 10% better. Context (category, hour, age) shifts the expected amount, but individual purchase amounts are mostly unpredictable from these features. The spend model is most useful for its SHAP explanations, which are compared against the fraud model.

### 3. Synthetic data

The dataset appears to be simulated (every merchant name begins with `fraud_`, the signature of the Sparkov transaction generator). Patterns such as the sharp step changes in spending at 12:00 and 22:00 are likely properties of the simulator and may not hold for real card data.

---

## Project Structure

<details>
<summary><strong>View Project Structure</strong></summary>

```
Project 3/
├── data/                    # Raw data and loader
│   ├── loader.py
│   ├── credit_card_transactions.csv
├── features/                # Leakage-free feature engineering with the rolling features
│   ├── engineering.py
│   └── rolling_features.py
├── models/                  # Training scripts with optimized params
│   ├── lightgbm_spend.py
│   ├── xgboost_spend.py
│   ├── mlp_spend.py
│   └── lightgbm_fraud.py
├── optimization/            # Optuna hyperparameter studies
│   ├── lightgbm_spend_tpe.py
│   ├── xgboost_spend_tpe.py
│   ├── mlp_spend_tpe.py
│   └── lightgbm_fraud_tpe.py
├── analysis/                # SHAP analysis and plots
│   ├── shap_analysis.py
│   ├── customer_split_check.py
│   └── plots/
├── plots/                   # EDA visualizations
│   ├── fraud_by_category.png
│   ├── fraud_rate.png
│   ├── spend_by_category.png
│   ├── spend_by_hour.png
│   └── spend_distribution.png
├── studies/                 # SQLite databases for Optuna results
└── README.md
```

</details>

---

## Usage

```bash
# Run optimized models
python -m models.lightgbm_spend
python -m models.xgboost_spend
python -m models.lightgbm_fraud

# Run hyperparameter optimization
python -m optimization.lightgbm_spend_tpe
python -m optimization.xgboost_spend_tpe
python -m optimization.lightgbm_fraud_tpe

# Generate SHAP plots (run the model scripts first so the saved models are current)
python -m analysis.shap_analysis

# Check fraud performance on unseen customers
python -m analysis.customer_split_check
```

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.12 |
| Tree Models | LightGBM 4.x, XGBoost 2.x |
| Deep Learning | PyTorch 2.x (MLP) |
| Optimization | Optuna 3.x (TPE sampler) |
| Interpretability | SHAP 0.44+ |
| Data Processing | pandas, numpy, scikit-learn |
| Environment | venv, joblib for model persistence |

---

## Conclusion

This project demonstrates that for this financial tabular dataset:

1. **LightGBM defaults provided strong baseline performance** - Tuning yielded no meaningful gain (144.27 to 144.55 RMSE), suggesting library defaults may suffice for similar structured transaction data

2. **XGBoost benefited from dataset-specific tuning** - Default parameters underperformed by 6.5%; Optuna optimization brought it to parity with LightGBM, though this result may not generalize to other datasets

3. **Class imbalance handling is essential for fraud detection** - The 155% F1 improvement came from scale_pos_weight optimization, not complex models

4. **Tree-based architectures outperformed neural networks on this tabular data** - MLP and LSTM underperformed trees by 1-25% regardless of tuning, consistent with broader findings on structured data

5. **Rigorous leakage auditing is non-negotiable** - A single leaked feature made spend RMSE look ~32% better than it really was (98.5 vs 144.28); proper validation protocols are essential for trustworthy results

6. **How you split the data changes the story** - A random split gives fraud F1 0.79, but a customer-grouped split gives ~0.5. Any real deployment that scores new customers should be validated with a customer-grouped or time-based split

**Answer to the core question:** Fraudulent transactions do mimic high-spending patterns in terms of category and timing. The distinguishing signature is not the transaction context itself, but whether that context represents a deviation from the individual user established behavior. This is why anomaly detection (rolling_zscore) outperforms raw amount prediction for fraud, while rolling baselines (rolling_mean) suffice for spend prediction.

---

## License

This project is for educational purposes. Dataset sourced from [Kaggle](https://www.kaggle.com/datasets/priyamchoksi/credit-card-transactions-dataset) under their terms of use.

---

## Author

Matt Raymond Ayento  
Nagoya University  
G30, 3rd year Automotive Engineering (Electrical, Electronics, Information Engineering)