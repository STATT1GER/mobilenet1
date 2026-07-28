"""new_images 폴더의 새 이미지를 분류하고 predictions.csv로 저장합니다."""

from pathlib import Path
import csv

from PIL import Image
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import mobilenet_v3_small

MODEL_PATH = Path("models/mobilenet_fabric_best.pth")
INPUT_DIR = Path("new_images")
OUTPUT_PATH = Path("results/predictions.csv")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def build_model(num_classes: int) -> nn.Module:
    """학습 때와 같은 구조의 MobileNet을 만듭니다."""
    model = mobilenet_v3_small(weights=None)
    input_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(input_features, num_classes)
    return model


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    class_to_idx = checkpoint["class_to_idx"]
    idx_to_class = {index: name for name, index in class_to_idx.items()}

    model = build_model(num_classes=len(class_to_idx)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()  # Dropout과 BatchNorm을 추론 모드로 바꾸므로 반드시 필요합니다.

    image_size = checkpoint.get("image_size", 224)
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    image_paths = sorted(
        path
        for path in INPUT_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(
            f"{INPUT_DIR}에 분류할 이미지가 없습니다. 새 이미지를 넣어 주세요."
        )

    rows: list[dict[str, str]] = []

    for image_path in image_paths:
        with Image.open(image_path) as image:
            rgb_image = image.convert("RGB")
            # 모델 입력은 (batch, channel, height, width)여야 하므로 batch 차원을 추가합니다.
            input_tensor = transform(rgb_image).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        predicted_index = int(probabilities.argmax().item())
        predicted_class = idx_to_class[predicted_index]
        confidence = float(probabilities[predicted_index].item())
        fail_probability = float(probabilities[class_to_idx["FAIL"]].item())

        rows.append({
            "file": str(image_path),
            "prediction": predicted_class,
            "confidence": f"{confidence:.6f}",
            "fail_probability": f"{fail_probability:.6f}",
        })
        print(
            f"{image_path.name}: {predicted_class} "
            f"(확신도 {confidence:.1%}, FAIL 확률 {fail_probability:.1%})"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["file", "prediction", "confidence", "fail_probability"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n결과 저장: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
