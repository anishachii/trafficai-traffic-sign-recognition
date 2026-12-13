import yaml
import torch
import mlflow

from pathlib import Path
from torch.utils.data import DataLoader
from torch import nn, optim

from src.models.cnn import TrafficSignCNN
from src.data.torch_dataset import TrafficSignTorchDataset


def main():

    with open("configs/train_config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    torch.manual_seed(config["training"]["seed"])

    device = torch.device("cpu")

    train_data = TrafficSignTorchDataset(
        config["dataset"]["root"],
        config["dataset"]["split"],
        "training",
        config["dataset"]["image_size"]
    )

    val_data = TrafficSignTorchDataset(
        config["dataset"]["root"],
        config["dataset"]["split"],
        "validation",
        config["dataset"]["image_size"]
    )

    train_loader = DataLoader(
        train_data,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_data,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=0
    )

    model = TrafficSignCNN(
        config["model"]["num_classes"]
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"]
    )

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    with mlflow.start_run():

        mlflow.log_params({
            "epochs": config["training"]["epochs"],
            "batch_size": config["training"]["batch_size"],
            "learning_rate": config["training"]["learning_rate"],
            "image_size": config["dataset"]["image_size"],
            "model": "TrafficSignCNN"
        })

        for epoch in range(config["training"]["epochs"]):

            model.train()
            train_loss = 0
            correct = 0
            total = 0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)

                optimizer.zero_grad()

                outputs = model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                correct += (outputs.argmax(1) == labels).sum().item()
                total += labels.size(0)

            train_accuracy = correct / total
            train_loss /= len(train_loader)

            model.eval()
            val_correct = 0
            val_total = 0
            val_loss = 0

            with torch.no_grad():
                for images, labels in val_loader:
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item()
                    val_correct += (
                        outputs.argmax(1) == labels
                    ).sum().item()
                    val_total += labels.size(0)

            val_accuracy = val_correct / val_total
            val_loss /= len(val_loader)

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy
            }, step=epoch + 1)

            print(
                f"Epoch {epoch + 1}/{config['training']['epochs']} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Accuracy: {train_accuracy:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Accuracy: {val_accuracy:.4f}"
            )

        Path("models/checkpoints").mkdir(
            parents=True, exist_ok=True
        )

        torch.save(
            model.state_dict(),
            "models/checkpoints/traffic_sign_cnn.pth"
        )

        mlflow.log_artifact(
            "models/checkpoints/traffic_sign_cnn.pth"
        )

        print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()