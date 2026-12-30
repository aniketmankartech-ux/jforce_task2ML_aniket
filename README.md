# Student Intervention Prediction (`needs_intervention_30d`)

Predicts whether an EdTech student will need academic or support intervention within 30 days using student background factors, LMS activity logs, and support ticket text.

---

## Project Files

* **`task2.py`** — Logistic Regression baseline pipeline.
* **`task2a.py`** — Final Random Forest model, validation metrics, scoring export, and visualization.
* **`predictions.csv`** — Logistic Regression baseline predictions (`student_row_id`, `needs_intervention_probability`, `needs_intervention_pred`).
* **`predictions_rf.csv`** — Final Random Forest predictions (`student_row_id`, `needs_intervention_probability`, `needs_intervention_pred`).

---

## Data Preprocessing & Feature Engineering

* **Data Merge:** Joined `StudentPerformanceFactors.csv` with the LMS train and scoring tables using a 1:1 inner join on `student_row_id`.
* **Engineered Features:**
  * `engagement_actions_14d` — Sum of logins, quiz attempts, and doubt messages over the past 14 days.
  * `learning_activity_30d` — Average completion percentage across lessons and video lectures over 30 days.
  * `days_inactive_flag` — Binary indicator (`1` if `days_since_last_login >= 7`, else `0`).
* **Leakage-Free Pipeline:** Applied an 80/20 stratified train/validation split (`random_state=42`) before fitting any transformers:
  * **Numeric features:** Imputed missing values with training medians and scaled with `StandardScaler`.
  * **Categorical features:** Imputed missing values with training modes and one-hot encoded with `pd.get_dummies` (aligned across train, validation, and scoring splits).
  * **Text (`support_ticket_text`):** Vectorized using `TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=2, sublinear_tf=True)`.

---

## Model Selection & Results

Because the dataset is imbalanced (~27% positive class), both models were trained with `class_weight="balanced"` and evaluated across multiple probability thresholds:

| Model | Threshold | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.40 | 0.5913 | 0.3780 | 0.7774 | 0.5087 |
| Logistic Regression | 0.50 | 0.6885 | 0.4499 | 0.6502 | 0.5318 |
| Logistic Regression | 0.60 | 0.7413 | 0.5248 | 0.5230 | 0.5239 |
| **Random Forest** | **0.40** | **0.7135** | **0.4797** | **0.6254** | **0.5429** |
| Random Forest | 0.50 | 0.7712 | 0.5918 | 0.5124 | 0.5492 |

### Final Model Choice
* **Algorithm:** `RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)`
* **Why Random Forest:** Captures non-linear interactions across behavioral, academic, and text features better than Logistic Regression.
* **Threshold Strategy:** Evaluated at **`0.40`** on validation—catching **62.5% of at-risk students (177/283)** while maintaining higher precision and F1-score than Logistic Regression—and applied a **`0.60`** threshold on final scoring (`predictions_rf.csv`) to prioritize high-confidence intervention alerts.

---

## Visual Validation

![Training Actual vs. Random Forest Predicted Points](scatter_comparison.png)

* **Clear Risk Separation:** Students in the bottom-left region (low 14-day engagement and low 30-day learning activity) are consistently flagged as needing intervention (`1`), including the simulated test case (`75%` intervention probability, marked by the red star).
* **Understanding the Overlap on the Left:** The training plot displays 4× more data points (`80%` split) projected onto just two axes—students with higher engagement can still require intervention due to low attendance, academic factors, or urgent support tickets captured by the model's other 3,000+ features.

---

## Sample Sanity Check

Testing a simulated at-risk student (`Hours_Studied=10`, `Attendance=65`, `login_days_14d=2`, `days_since_last_login=9`, `lessons_completed_pct=30.0`, `video_watch_pct=25.0`, and support ticket `"I cannot access the video lectures and am falling behind on quizzes."`):

* **Predicted Intervention Probability:** `75.00%`
* **Predicted Class (`threshold >= 0.50`):** `1` (Needs Intervention)

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip install pandas numpy scikit-learn matplotlib
   ```
2. **Place data files in the project root:**
   * `StudentPerformanceFactors.csv`
   * `task2_edtech_private_lms_train.csv`
   * `task2_edtech_private_lms_scoring.csv`
3. **Run the final model script:**
   ```bash
   python task2a.py
   ```
   This generates `predictions_rf.csv` and displays the validation scatter plot.
