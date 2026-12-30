import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

base = pd.read_csv("StudentPerformanceFactors.csv")
lms_train = pd.read_csv("task2_edtech_private_lms_train.csv")
lms_scoring = pd.read_csv("task2_edtech_private_lms_scoring.csv")
base["student_row_id"] = base.index
df = pd.DataFrame(base)
df1 = pd.DataFrame(lms_train)
# print(df1.isnull().sum())
# print("_______________________________________")
# print(df.isnull().sum())
# print("**********************************************")
# print(df.duplicated().sum())

train = base.merge(lms_train,on="student_row_id",how="inner",validate="1:1")
# print("_______________________________________")
df2 = pd.DataFrame(train)
# print(df2.isnull().sum())
# print("**********************************************")
# print(df2.duplicated().sum())
# print("_______________________________________")
scoring = base.merge(lms_scoring,on="student_row_id",how="inner",validate="1:1")
df3=pd.DataFrame(scoring)
# print(df3.isnull().sum())
# print("**********************************************")
# print(df3.duplicated().sum())
# print("_______________________________________")
def add_features(frame):
    frame = frame.copy()
    frame["engagement_actions_14d"] = (
        frame["login_days_14d"].fillna(0)
        + frame["quiz_attempts_14d"].fillna(0)
        + frame["doubt_messages_14d"].fillna(0)
    )
    frame["learning_activity_30d"] = (
        frame["lessons_completed_pct"].fillna(0)
        + frame["video_watch_pct"].fillna(0)
    ) / 2
    frame["days_inactive_flag"] = (
        frame["days_since_last_login"].fillna(0) >= 7
    ).astype(int)
    return frame

train = add_features(train)
scoring = add_features(scoring)

X = train.drop(columns=["student_row_id","needs_intervention_30d"])

y =train["needs_intervention_30d"].astype(int)

X_scoring= scoring.drop(columns=["student_row_id"])


X["support_ticket_text"] = X["support_ticket_text"].fillna("").astype(str)

X_scoring["support_ticket_text"] = X_scoring["support_ticket_text"].fillna("").astype(str)


categorical_cols = (X.drop(columns=["support_ticket_text"]).select_dtypes(include=["object","category","bool"]).columns.tolist())

numeric_cols = (
    X.drop(columns=["support_ticket_text"]).select_dtypes(include=[np.number]).columns.to_list()
)

def prepare_features(train_df, test_df, scoring_df):
    train_df = train_df.copy()
    test_df = test_df.copy()
    scorind_df = scoring_df.copy()
    for col in numeric_cols:
        median_val = train_df[col].median()
        train_df[col] = train_df[col].fillna(median_val)
        test_df[col] = test_df[col].fillna(median_val)
        scoring_df[col] = scoring_df[col].fillna(median_val)

    for col in categorical_cols:
        mode_val = train_df[col].mode()[0]
        train_df[col]=train_df[col].fillna(mode_val)
        test_df[col]=test_df[col].fillna(mode_val)
        scoring_df[col] = scoring_df[col].fillna(mode_val)


    scaler = StandardScaler()
    train_num = pd.DataFrame(scaler.fit_transform(train_df[numeric_cols]),columns=numeric_cols,index=train_df.index)

    test_num = pd.DataFrame(scaler.transform(test_df[numeric_cols]),columns=numeric_cols,index=test_df.index)

    scoring_num = pd.DataFrame(scaler.transform(scoring_df[numeric_cols]), columns=numeric_cols, index=scoring_df.index)


    train_cat = pd.get_dummies(train_df[categorical_cols],dtype=float)
    test_cat = pd.get_dummies(test_df[categorical_cols],dtype=float)

    test_cat = test_cat.reindex(columns=train_cat.columns,fill_value=0.0)
    scoring_cat = pd.get_dummies(scoring_df[categorical_cols], dtype=float).reindex(columns=train_cat.columns, fill_value=0.0)

    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1,2),min_df=2,sublinear_tf=True)
    train_text = pd.DataFrame(tfidf.fit_transform(train_df["support_ticket_text"]).toarray(),columns=tfidf.get_feature_names_out(),index=train_df.index)

    test_text = pd.DataFrame(tfidf.transform(test_df["support_ticket_text"]).toarray(),columns=tfidf.get_feature_names_out(),index=test_df.index)
    scoring_text = pd.DataFrame(tfidf.transform(scoring_df["support_ticket_text"]).toarray(), columns=tfidf.get_feature_names_out(), index=scoring_df.index)

    X_train_final = pd.concat([train_num,train_cat,train_text],axis=1)
    X_test_final = pd.concat([test_num, test_cat, test_text], axis=1)
    X_scoring_final = pd.concat([scoring_num, scoring_cat, scoring_text], axis=1)

    return X_train_final, X_test_final, X_scoring_final


X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20,random_state=42,stratify=y)

X_train_ready, X_val_ready, X_scoring_ready = prepare_features(X_train, X_test, X_scoring)

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    C=1.0, solver="liblinear",
    random_state=42
)
model.fit(X_train_ready,y_train)

val_probability = model.predict_proba(X_val_ready)[:, 1]
val_prediction = (val_probability >= 0.40).astype(int)

print("\nVALIDATION METRICS")
print(f"Accuracy : {accuracy_score(y_test, val_prediction):.4f}")
print(f"Precision: {precision_score(y_test, val_prediction, zero_division=0):.4f}")
print(f"Recall   : {recall_score(y_test, val_prediction, zero_division=0):.4f}")
print(f"F1-score : {f1_score(y_test, val_prediction, zero_division=0):.4f}")
print("Confusion matrix (rows=true, columns=predicted):")
print(confusion_matrix(y_test, val_prediction))
print("\nClassification report:")
print(classification_report(y_test, val_prediction, zero_division=0))

final_probability = model.predict_proba(X_scoring_ready)[:, 1]
final_prediction = (final_probability >= 0.60).astype(int)

predictions = pd.DataFrame({
    "student_row_id": scoring["student_row_id"].astype(int),
    "needs_intervention_probability": final_probability,
    "needs_intervention_pred": final_prediction
})
predictions.to_csv("predictions.csv", index=False)
print(f"\nSaved predictions.csv with {len(predictions)} rows.")





sample_student = X.iloc[[0]].copy()


sample_student["Hours_Studied"] = 10
sample_student["Attendance"] = 65
sample_student["login_days_14d"] = 2
sample_student["days_since_last_login"] = 9
sample_student["lessons_completed_pct"] = 30.0
sample_student["video_watch_pct"] = 25.0
sample_student["support_ticket_text"] = "I cannot access the video lectures and am falling behind on quizzes."



sample_student = add_features(sample_student)

_, _, sample_ready = prepare_features(X_train, X_test, sample_student)
prob = model.predict_proba(sample_ready)[:, 1][0]
pred = int(prob >= 0.50)

print(f"\nSample Student Intervention Probability: {prob:.2%}")
print(f"Needs Intervention (0=No, 1=Yes): {pred}")



import matplotlib.pyplot as plt

x_feat = "engagement_actions_14d"
y_feat = "learning_activity_30d"

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True)

# --- Plot 1: Training Data (Actual Classes) ---
for cls, color, label in [(0, "#4C72B0", "0: No Intervention"), (1, "#DD8452", "1: Needs Intervention")]:
    mask = (y_train == cls)
    axes[0].scatter(
        X_train.loc[mask, x_feat],
        X_train.loc[mask, y_feat],
        c=color, label=label, alpha=0.6, edgecolors="w", s=40
    )
axes[0].set_title("Training Data (Actual Labels)")
axes[0].set_xlabel(x_feat)
axes[0].set_ylabel(y_feat)
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.4)

# --- Plot 2: Validation Data (Logistic Regression Predicted Classes) ---
for cls, color, label in [(0, "#4C72B0", "Predicted 0 (Val @ 0.40)"), (1, "#DD8452", "Predicted 1 (Val @ 0.40)")]:
    mask = (val_prediction == cls)
    axes[1].scatter(
        X_test.loc[mask, x_feat],
        X_test.loc[mask, y_feat],
        c=color, label=label, alpha=0.6, edgecolors="w", s=40
    )

# Highlight sample_student on the predicted plot
axes[1].scatter(
    sample_student[x_feat],
    sample_student[y_feat],
    c="red", marker="*", s=250, edgecolors="black",
    label=f"Sample Student (Pred={pred}, {prob:.0%})"
)
axes[1].set_title("Logistic Regression Predicted Points")
axes[1].set_xlabel(x_feat)
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()
