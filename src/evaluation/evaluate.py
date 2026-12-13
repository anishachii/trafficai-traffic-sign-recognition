
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
import mlflow

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from src.models.cnn import TrafficSignCNN
from src.data.torch_dataset import TrafficSignTorchDataset


def main():

    # 1. Load configuration
    with open("configs/train_config.yaml", "r") as file:
        config = yaml.safe_load(file)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 2. Load validation dataset
    dataset = TrafficSignTorchDataset(
        root_dir=config["dataset"]["root"],
        split_file=config["dataset"]["split"],
        mode="validation",
        image_size=config["dataset"]["image_size"]
    )

    loader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=0
    )

    # 3. Load trained CNN model
    model = TrafficSignCNN(
        num_classes=config["model"]["num_classes"]
    ).to(device)

    checkpoint = torch.load(
        "models/checkpoints/traffic_sign_cnn.pth",
        map_location=device
    )

    model.load_state_dict(checkpoint)
    model.eval()

    # 4. Generate predictions
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:

            images = images.to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(labels.numpy())

    # 5. Calculate evaluation metrics
    accuracy = accuracy_score(
        all_labels, all_predictions
    )

    precision_macro = precision_score(
        all_labels, all_predictions,
        average="macro", zero_division=0
    )

    recall_macro = recall_score(
        all_labels, all_predictions,
        average="macro", zero_division=0
    )

    f1_macro = f1_score(
        all_labels, all_predictions,
        average="macro", zero_division=0
    )

    f1_weighted = f1_score(
        all_labels, all_predictions,
        average="weighted", zero_division=0
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(43)),
        zero_division=0
    )

    # 6. Print results
    print("\n========== EVALUATION RESULTS ==========")

    print(f"Accuracy:       {accuracy:.4f}")
    print(f"Macro Precision: {precision_macro:.4f}")
    print(f"Macro Recall:    {recall_macro:.4f}")
    print(f"Macro F1-score:  {f1_macro:.4f}")
    print(f"Weighted F1:     {f1_weighted:.4f}")

    print("\nClassification Report:")
    print(report)

    # 7. Save reports
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    with open(
        reports_dir / "classification_report.txt", "w"
    ) as file:

        file.write("TRAFFICAI EVALUATION RESULTS\n\n")
        file.write(f"Accuracy: {accuracy:.4f}\n")
        file.write(f"Macro Precision: {precision_macro:.4f}\n")
        file.write(f"Macro Recall: {recall_macro:.4f}\n")
        file.write(f"Macro F1-score: {f1_macro:.4f}\n")
        file.write(f"Weighted F1-score: {f1_weighted:.4f}\n\n")
        file.write(report)

    # 8. Generate confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(43))
    )

    plt.figure(figsize=(16, 14))
    plt.imshow(cm)
    plt.title("Traffic Sign Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.colorbar()
    plt.savefig(
        reports_dir / "confusion_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()

    # 9. Log evaluation metrics in MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("TrafficAI_Training")

    with mlflow.start_run(run_name="CNN_Evaluation"):

        mlflow.log_param("model", "TrafficSignCNN")
        mlflow.log_param("evaluation_dataset", "GTSRB Validation")

        mlflow.log_metric("validation_accuracy", accuracy)
        mlflow.log_metric("macro_precision", precision_macro)
        mlflow.log_metric("macro_recall", recall_macro)
        mlflow.log_metric("macro_f1", f1_macro)
        mlflow.log_metric("weighted_f1", f1_weighted)

        mlflow.log_artifact(
            str(reports_dir / "classification_report.txt")
        )

        mlflow.log_artifact(
            str(reports_dir / "confusion_matrix.png")
        )

    print("\nEvaluation completed successfully!")
    print("Reports saved in reports/")
    print("Evaluation metrics logged in MLflow.")


if __name__ == "__main__":
    main()
