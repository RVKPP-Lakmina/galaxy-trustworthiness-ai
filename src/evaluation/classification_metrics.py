from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
# import numpy as np

def compute_classification_metrics(y_true, y_pred):
    """
    Computes classification metrics including accuracy, F1 score, and confusion matrix.

    Args:
        y_true (list or np.ndarray): True labels.
        y_pred (list or np.ndarray): Predicted labels.
    
    Returns:
        dict: A dictionary containing accuracy, F1 score, and confusion matrix.
    """

    accuracy = accuracy_score(y_true, y_pred)

    # Macro-F1 prevents dominant classes from artificially inflanting the score
    f1 = f1_score(y_true, y_pred, average='macro')

    conf_matrix = confusion_matrix(y_true, y_pred)

    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'confusion_matrix': conf_matrix
    }