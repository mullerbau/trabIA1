
import sys
import json
import argparse
import traceback

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image


class CarCNN(nn.Module):
    def __init__(self, num_classes):
        super(CarCNN, self).__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.pool_final = nn.AdaptiveAvgPool2d((4, 4))  # garante saída fixa independente do tamanho
        self.flatten = nn.Flatten()

        self.classifier = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)   # 5 classes: esportivo, suv, ret, sedan, trail
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.pool_final(x)
        x = self.flatten(x)
        return self.classifier(x)


def print_json(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def load_model(model_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False
    )

    classes = []
    state_dict = None
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("state_dict") or checkpoint.get("model_state_dict") or checkpoint
        classes = checkpoint.get("classes", [])
    else:
        state_dict = checkpoint

    if not classes:
        classes = ["esportivo", "suv", "ret", "sedan", "trail"]

    num_classes = len(classes)
    if state_dict:
        for key in state_dict.keys():
            if key.endswith("classifier.3.weight") or key.endswith("classifier.3.bias"):
                num_classes = state_dict[key].shape[0]
                break

    if len(classes) != num_classes:
        classes = [f"classe_{i}" for i in range(num_classes)]

    model = CarCNN(num_classes=num_classes).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    return model, classes, {}, device, transform


def predict_image(model, classes, device, transform, image_path):
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        predicted_index = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[predicted_index].item())

    if classes and predicted_index < len(classes):
        predicted_class = classes[predicted_index]
    else:
        predicted_class = f"classe_indice_{predicted_index}_sem_nome_no_checkpoint"

    top_k = min(3, probabilities.shape[0])

    top_values, top_indices = torch.topk(probabilities, k=top_k)

    top_predictions = []

    for value, index in zip(top_values.tolist(), top_indices.tolist()):
        index = int(index)

        if classes and index < len(classes):
            class_name = classes[index]
        else:
            class_name = f"classe_indice_{index}_sem_nome_no_checkpoint"

        top_predictions.append({
            "class": class_name,
            "index": index,
            "confidence": float(value)
        })

    return {
        "predictedClass": predicted_class,
        "predictedIndex": predicted_index,
        "confidence": confidence,
        "topPredictions": top_predictions
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    try:
        model, classes, config, device, transform = load_model(args.model)

        print_json({
            "status": "ready",
            "message": "Modelo carregado com sucesso.",
            "device": device,
            "classes": classes,
            "config": config
        })

    except Exception as e:
        print_json({
            "status": "startup_error",
            "message": str(e),
            "traceback": traceback.format_exc()
        })
        sys.exit(1)

    for line in sys.stdin:
        try:
            request = json.loads(line)

            request_id = request.get("id")
            image_path = request.get("imagePath")

            if not image_path:
                raise ValueError("Campo imagePath não foi informado.")

            result = predict_image(
                model=model,
                classes=classes,
                device=device,
                transform=transform,
                image_path=image_path
            )

            print_json({
                "id": request_id,
                "ok": True,
                "result": result
            })

        except Exception as e:
            print_json({
                "id": request.get("id") if "request" in locals() else None,
                "ok": False,
                "error": str(e),
                "traceback": traceback.format_exc()
            })


if __name__ == "__main__":
    main()
