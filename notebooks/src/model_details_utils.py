from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix
from sklearn.metrics import recall_score, precision_score
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pathlib import Path

sns.set_theme(style="whitegrid")

FIGURES_FOLDER_PATH = Path("../reports/figures")

def print_scores(y_test, y_pred, model, title, is_show_figures=True):
    print('Accuracy:', round( accuracy_score(y_test, y_pred), 4) )
    
    print('ROC-AUC:', round( roc_auc_score(y_test, y_pred), 4) )
    
    print('F1-Score:', round( f1_score(y_test, y_pred), 4) )
    print('Precision:', round( precision_score(y_test, y_pred), 4) )
    print('Recall:', round( recall_score(y_test, y_pred), 4) )
    #print('Confusion Matrix:\n', confusion_matrix(y_test, y_pred) )

    if is_show_figures:
        fig, axes = plt.subplots(1, 2, figsize=(13, 13))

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
            y_pred, 
            ax=axes[1]
        )
        axes[1].set_title(f"ROC-Curve (ROC-AUC Score={round( roc_auc_score(y_test, y_pred), 4)})")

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