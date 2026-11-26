import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def evaluate_predictions(y_true, y_pred, scores):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    scores = np.asarray(scores)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "roc_auc": (
            roc_auc_score(y_true, scores)
            if len(np.unique(y_true)) == 2
            else None
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "false_positive_rate": (
            fp / (fp + tn) if (fp + tn) else 0
        ),
        "false_negative_rate": (
            fn / (fn + tp) if (fn + tp) else 0
        )
    }

    return metrics


if __name__ == "__main__":

    from backend.inference import GhostSignalInference

    engine = GhostSignalInference()
    result = engine.evaluate_fd001()

    y_true = [
        item["actual_label"]
        for item in result["results"]
    ]

    y_pred = [
        item["predicted_label"]
        for item in result["results"]
    ]

    scores = [
        item["anomaly_score"]
        for item in result["results"]
    ]

    metrics = evaluate_predictions(
        y_true, y_pred, scores
    )

    print("\nGHOSTSIGNAL EVALUATION")
    print("=" * 45)

    for key, value in metrics.items():
        print(f"{key:25}: {value}")

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["Normal", "Near-Failure"],
            zero_division=0
        )
    )
