import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.utils import to_b64

def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

def per_class_metrics(y_true, y_pred):
    classes = sorted(np.unique(y_true))
    metrics = {}

    for cls in classes:
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0

        metrics[cls] = {'precision': prec, 'recall': rec, 'f1': f1}

    return metrics

def confusion_matrix(y_true, y_pred):
    classes = sorted(np.unique(y_true))
    n_classes = len(classes)
    cm = np.zeros((n_classes, n_classes), dtype=int)

    for i, true_cls in enumerate(classes):
        for j, pred_cls in enumerate(classes):
            cm[i, j] = np.sum((y_true == true_cls) & (y_pred == pred_cls))

    return cm, classes

def plot_confusion_matrix(y_true, y_pred):
    cm, classes = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes,
                yticklabels=classes, ax=ax, cbar=False)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix - Triage Level Predictions')
    return fig

def plot_per_class_f1(y_true, y_pred):
    metrics = per_class_metrics(y_true, y_pred)
    levels = sorted(metrics.keys())
    f1_scores = [metrics[lvl]['f1'] for lvl in levels]
    labels = [f'Level {lvl}' for lvl in levels]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, f1_scores, color=['#d62728' if lvl == 1 else '#ff7f0e' if lvl == 2
                                              else '#2ca02c' if lvl == 3 else '#1f77b4' if lvl == 4 else '#9467bd'
                                              for lvl in levels])
    ax.set_ylabel('F1 Score')
    ax.set_title('Per-Class F1 Scores by Triage Level')
    ax.set_ylim([0, 1])

    for bar, score in zip(bars, f1_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.3f}', ha='center', va='bottom', fontsize=10)
    return fig

def plot_feature_importance(corr_with_level):
    top_feats = corr_with_level.head(10)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(range(len(top_feats)), top_feats.values)
    ax.set_yticks(range(len(top_feats)))
    ax.set_yticklabels(top_feats.index)
    ax.set_xlabel('Correlation with Triage Level')
    ax.set_title('Top 10 Features by Correlation with Severity')

    for i, (bar, val) in enumerate(zip(bars, top_feats.values)):
        ax.text(val, bar.get_y() + bar.get_height()/2.,
                f'{val:.3f}', va='center', ha='left', fontsize=9)
    return fig

def plot_resource_allocation(y_pred):
    levels = sorted(np.unique(y_pred))
    counts = np.array([np.sum(y_pred == lvl) for lvl in levels])
    pct = counts / counts.sum() * 100

    staffing = {1: 'Critical\nResuscitation', 2: 'High\nEmergent',
                3: 'Moderate\nUrgent', 4: 'Low\nLess Urgent', 5: 'Minimal\nNon-Urgent'}
    staff_rec = {1: 20, 2: 15, 3: 10, 4: 5, 5: 2}

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4', '#9467bd']
    bars = ax.bar(range(len(levels)), pct, color=colors[:len(levels)])

    ax.set_ylabel('% of Predicted Patients')
    ax.set_title('Predicted Patient Distribution & Staffing Recommendations')
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f'Level {lvl}\n({staffing.get(lvl, "Unknown")})' for lvl in levels], fontsize=9)

    for bar, cnt, p in zip(bars, counts, pct):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{p:.1f}%\n({cnt})', ha='center', va='bottom', fontsize=9)

    return fig

def efficiency_baseline_vs_model(y_true, y_pred):
    """Compare the model with always predicting the most common triage level."""
    model_acc = np.mean(y_true == y_pred)
    values, counts = np.unique(y_true, return_counts=True)
    baseline_acc = counts.max() / len(y_true)
    lift_pts = (model_acc - baseline_acc) * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    methods = [f'Always predict Level {values[counts.argmax()]}', 'Triage model']
    accs = [baseline_acc, model_acc]
    bars = ax.bar(methods, accs, color=['#cccccc', '#2b6cb0'])
    ax.set_ylabel('Accuracy on held-out patients')
    ax.set_title(f'Model vs Majority-Class Baseline (+{lift_pts:.1f} points)')
    ax.set_ylim([0, 1])
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                f'{acc*100:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    return fig, baseline_acc
