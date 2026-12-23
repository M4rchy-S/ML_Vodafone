from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pathlib import Path

sns.set_theme(style="whitegrid")

FIGURES_FOLDER_PATH = Path("../reports/figures")

def print_scores(y_test, y_pred, y_score, model, title, is_show_figures=True):
    pr_precision, pr_recall, _ = precision_recall_curve(y_test, y_score)
    pr_auc = auc(pr_recall, pr_precision)

    print('Accuracy:', round( accuracy_score(y_test, y_pred), 4) )
    print('ROC-AUC:', round( roc_auc_score(y_test, y_score), 4) )
    print('PR-AUC:', round(pr_auc, 4))
    print('Average Precision (AP):', round( average_precision_score(y_test, y_score), 4) )
    print('F1-Score:', round( f1_score(y_test, y_pred), 4) )
    print('Precision:', round( precision_score(y_test, y_pred), 4) )
    print('Recall:', round( recall_score(y_test, y_pred), 4) )

    if is_show_figures:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            y_pred,
            display_labels=model.classes_,
            ax=axes[0],
            colorbar=False
        )
        axes[0].set_title(f"Confusion Matrix (F1-Score={round( f1_score(y_test, y_pred), 4)})")

        RocCurveDisplay.from_predictions(
            y_test,
            y_score,
            ax=axes[1]
        )
        axes[1].set_title(f"ROC Curve (ROC-AUC={round( roc_auc_score(y_test, y_score), 4)})")

        PrecisionRecallDisplay.from_predictions(
            y_test,
            y_score,
            ax=axes[2]
        )
        axes[2].set_title(
            f"Precision-Recall Curve (PR-AUC={round(pr_auc, 4)})"
        )

        plt.tight_layout()
        plt.show()

        fig.savefig(FIGURES_FOLDER_PATH / f"{title}.png", dpi=150, bbox_inches="tight")



def print_importance_coeff(model, X, size_x=10, size_y=47):

    coefficients = model.coef_[0]
    feature_names = X.columns

    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': coefficients
    }).sort_values(by='Importance')

    print(importance_df)

    plt.figure(figsize=(size_x, size_y))
    colors = ['green' if val > 0 else 'red' for val in importance_df['Importance']]
    plt.barh(importance_df['Feature'], importance_df['Importance'], color=colors)
    plt.axvline(0, color='black', linewidth=0.8, linestyle='--')  # reference line at zero
    plt.title('Feature Importance in Logistic Regression')
    plt.xlabel('Coefficient Value')
    plt.ylabel('Features')
    plt.tight_layout()
    plt.show()