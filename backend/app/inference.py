
import base64
import time
from io import BytesIO

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms

from src.models.cnn import TrafficSignCNN
from src.preprocessing.image_preprocessing import preprocess_image


CLASS_NAMES = {
    0: "Speed limit (20 km/h)",
    1: "Speed limit (30 km/h)",
    2: "Speed limit (50 km/h)",
    3: "Speed limit (60 km/h)",
    4: "Speed limit (70 km/h)",
    5: "Speed limit (80 km/h)",
    6: "End of speed limit (80 km/h)",
    7: "Speed limit (100 km/h)",
    8: "Speed limit (120 km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 tons"
}


class TrafficSignPredictor:

    def __init__(
        self,
        checkpoint_path="models/checkpoints/traffic_sign_cnn.pth"
    ):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = TrafficSignCNN(num_classes=43)

        state_dict = torch.load(
            checkpoint_path,
            map_location=self.device
        )

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            )
        ])

    def _get_top_predictions(self, probabilities):

        top_probabilities, top_classes = torch.topk(
            probabilities,
            k=5,
            dim=1
        )

        predictions = []

        for class_id, confidence in zip(
            top_classes[0].tolist(),
            top_probabilities[0].tolist()
        ):

            predictions.append({
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "confidence": float(confidence)
            })

        return predictions

    # Standard prediction with Top-5 results and latency
    def predict(self, image: Image.Image):

        start_time = time.perf_counter()

        processed_image = preprocess_image(
            image,
            image_size=64
        )

        input_tensor = self.transform(
            processed_image
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():

            outputs = self.model(input_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

        top_predictions = self._get_top_predictions(
            probabilities
        )

        best_prediction = top_predictions[0]

        latency_ms = (time.perf_counter() - start_time) * 1000

        return {
            "predicted_class": best_prediction["class_id"],
            "class_name": best_prediction["class_name"],
            "confidence": best_prediction["confidence"],
            "top_predictions": top_predictions,
            "latency_ms": round(latency_ms, 2)
        }

    # Prediction with Grad-CAM, Top-5 results and latency
    def predict_with_visualization(self, image: Image.Image):

        start_time = time.perf_counter()

        processed_image = preprocess_image(
            image,
            image_size=64
        )

        input_tensor = self.transform(
            processed_image
        ).unsqueeze(0).to(self.device)

        activations = []
        gradients = []

        def save_activation(module, inputs, output):

            activations.append(output)

            output.register_hook(
                lambda grad: gradients.append(grad)
            )

        target_layer = self.model.features[6]

        handle = target_layer.register_forward_hook(
            save_activation
        )

        self.model.zero_grad()

        try:

            with torch.enable_grad():

                outputs = self.model(input_tensor)

                probabilities = torch.softmax(
                    outputs,
                    dim=1
                )

                top_predictions = self._get_top_predictions(
                    probabilities
                )

                best_prediction = top_predictions[0]

                class_id = best_prediction["class_id"]

                outputs[0, class_id].backward()

        finally:
            handle.remove()

        weights = gradients[0].mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (
            weights * activations[0]
        ).sum(dim=1)

        cam = torch.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(64, 64),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        cam = cam / (cam.max() + 1e-8)

        heatmap = np.zeros(
            (64, 64, 3),
            dtype=np.uint8
        )

        heatmap[:, :, 0] = (
            cam * 255
        ).astype(np.uint8)

        heatmap_image = Image.fromarray(heatmap)

        original_image = processed_image.resize(
            (64, 64)
        )

        overlay = Image.blend(
            original_image,
            heatmap_image,
            alpha=0.4
        )

        buffer = BytesIO()

        overlay.save(
            buffer,
            format="PNG"
        )

        image_base64 = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        latency_ms = (time.perf_counter() - start_time) * 1000

        return {
            "predicted_class": best_prediction["class_id"],
            "class_name": best_prediction["class_name"],
            "confidence": best_prediction["confidence"],
            "top_predictions": top_predictions,
            "visualization": image_base64,
            "latency_ms": round(latency_ms, 2)
        }
