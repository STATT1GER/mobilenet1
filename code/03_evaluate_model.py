"""테스트 데이터로 MobileNet 모델의 정확도와 FAIL 탐지 성능을 평가합니다."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v3_small

DATA_DIR = Path("data/processed/test")
MODEL_PATH = Path("models/mobilenet_fabric_best.pth")
RESULT_DIR = Path("results")


def build_model(num_classes: int) -> nn.Module:
    """학습 코드와 똑같은 구조의 빈 MobileNet을 만듭니다."""
    # 저장된 가중치를 곧 불러오므로 pretrained weights를 다시 받지 않습니다.
    model = mobilenet_v3_small(weights=None)
    input_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(input_features, num_classes)
    return model


def safe_divide(numerator: int, denominator: int) -> float:
    """분모가 0일 때 오류 대신 0.0을 반환합니다."""
    return numerator / denominator if denominator else 0.0


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    class_to_idx = checkpoint["class_to_idx"]
    idx_to_class = {index: name for name, index in class_to_idx.items()}

    image_size = checkpoint.get("image_size", 224)
    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    test_dataset = datasets.ImageFolder(DATA_DIR, transform=test_transform)
    if test_dataset.class_to_idx != class_to_idx:
        raise ValueError(
            f"학습 클래스 {class_to_idx}와 테스트 클래스 "
            f"{test_dataset.class_to_idx}가 다릅니다."
        )

    test_loader = DataLoader(
        test_dataset, batch_size=32, shuffle=False, num_workers=0
    )

    model = build_model(num_classes=len(class_to_idx)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_labels: list[int] = []
    all_predictions: list[int] = []

    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            predictions = logits.argmax(dim=1).cpu()
            all_labels.extend(labels.tolist())
            all_predictions.extend(predictions.tolist())

    # 현장에서는 불량(FAIL)을 놓치지 않는 것이 중요하므로 FAIL을 양성으로 봅니다.
    fail_index = class_to_idx["FAIL"]
    tp = sum(p == fail_index and y == fail_index for p, y in zip(all_predictions, all_labels))
    tn = sum(p != fail_index and y != fail_index for p, y in zip(all_predictions, all_labels))
    fp = sum(p == fail_index and y != fail_index for p, y in zip(all_predictions, all_labels))
    fn = sum(p != fail_index and y == fail_index for p, y in zip(all_predictions, all_labels))

    accuracy = safe_divide(tp + tn, tp + tn + fp + fn)
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = safe_divide(2 * precision * recall, precision + recall)

    print("사용 장치:", device)
    print("클래스 번호:", class_to_idx)
    print(f"테스트 이미지: {len(test_dataset)}장")
    print(f"정확도          : {accuracy:.3f}")
    print(f"FAIL 정밀도     : {precision:.3f}")
    print(f"FAIL 재현율     : {recall:.3f}")
    print(f"FAIL F1 점수    : {f1:.3f}")
    print(f"TP={tp}, TN={tn}, FP={fp}, FN={fn}")

    # 행은 실제값, 열은 예측값입니다. 순서는 [FAIL, OK]로 고정합니다.
    confusion = [[tp, fn], [fp, tn]]
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(confusion, cmap="Blues")
    axis.set_xticks([0, 1], ["FAIL", "OK"])
    axis.set_yticks([0, 1], ["FAIL", "OK"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title("MobileNet Confusion Matrix")

    for row in range(2):
        for column in range(2):
            axis.text(column, row, confusion[row][column], ha="center", va="center")

    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    output_path = RESULT_DIR / "confusion_matrix.png"
    fig.savefig(output_path, dpi=150)
    print("혼동 행렬 저장:", output_path)

    # idx_to_class도 출력해 저장된 모델의 클래스 의미를 사람이 확인하게 합니다.
    print("번호 -> 클래스:", idx_to_class)


if __name__ == "__main__":
    main()
