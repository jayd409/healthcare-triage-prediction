import numpy as np
from src.data import load_data
from src.features import engineer_features
from src.model import DecisionTree, OneVsRest
from src.evaluation import (accuracy, per_class_metrics, plot_confusion_matrix,
                            plot_per_class_f1, plot_feature_importance,
                            plot_resource_allocation, efficiency_baseline_vs_model)
from src.utils import save_html

print("=" * 60)
print("Healthcare Triage Prediction System")
print("=" * 60)

print("\n[1/5] Loading patient data...")
df = load_data()
print(f"Loaded {len(df)} patient records")

print("\n[2/5] Engineering features...")
X, y, feat_names, corr = engineer_features(df)
print(f"Engineered {X.shape[1]} features")

print("\n[3/5] Training decision tree model...")
dt = DecisionTree(max_depth=4, min_samples_split=10)
dt.fit(X.values, y)
y_pred = dt.predict(X.values)
dt_acc = accuracy(y, y_pred)
print(f"Decision Tree Accuracy: {dt_acc*100:.2f}%")

print("\n[4/5] Training logistic regression (one-vs-rest)...")
ovr = OneVsRest(lr=0.05, epochs=100)
ovr.fit(X.values, y)
y_pred_ovr = ovr.predict(X.values)
ovr_acc = accuracy(y, y_pred_ovr)
print(f"One-vs-Rest LR Accuracy: {ovr_acc*100:.2f}%")

print("\n[5/5] Generating evaluation metrics and dashboard...")
metrics = per_class_metrics(y, y_pred)
print("\nPer-Class Metrics (Decision Tree):")
for cls in sorted(metrics.keys()):
    m = metrics[cls]
    print(f"  Level {cls}: Precision={m['precision']:.3f}, Recall={m['recall']:.3f}, F1={m['f1']:.3f}")

fig_cm = plot_confusion_matrix(y, y_pred)
fig_f1 = plot_per_class_f1(y, y_pred)
fig_feat = plot_feature_importance(corr)
fig_res = plot_resource_allocation(y_pred)
fig_eff, improvement = efficiency_baseline_vs_model(y, y_pred)

kpis = [
    ('Total Patients', f"{len(df):,}"),
    ('Model Accuracy', f"{dt_acc*100:.1f}%"),
    ('Most Common Level', f"Level {np.bincount(y_pred).argmax()}"),
    ('Efficiency Gain', f"+{improvement:.1f}%"),
]

charts = [
    ('Confusion Matrix', fig_cm),
    ('Per-Class F1 Scores', fig_f1),
    ('Feature Importance', fig_feat),
    ('Patient Distribution & Staffing', fig_res),
    ('Model vs Random Baseline', fig_eff),
]

save_html(charts, 'Patient Triage Prediction Dashboard', kpis=kpis,
          path='outputs/triage_dashboard.html')

print("\n" + "=" * 60)
print(f"✓ Dashboard saved to outputs/triage_dashboard.html")
print("=" * 60)
