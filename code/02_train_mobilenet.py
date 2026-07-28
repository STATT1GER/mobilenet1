"""MobileNetV3-Small 전이학습으로 직물 OK/FAIL 분류 모델을 학습합니다."""

from pathlib import Path
import random

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "mobilenet_fabric_best.pth"

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 32
HEAD_EPOCHS = 5       # 1단계: 새 분류기만 학습
FINE_TUNE_EPOCHS = 5  # 2단계: 뒤쪽 특징 추출 층도 함께 미세 조정


def set_seed(seed: int) -> None:
    """실행할 때마다 가능한 한 같은 결과가 나오도록 난수를 고정합니다."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loaders() -> tuple[dict[str, DataLoader], dict[str, int], list[int]]:
    """학습·검증 데이터를 읽고 DataLoader를 만듭니다."""
    # ImageNet으로 사전학습된 MobileNet이 사용한 평균과 표준편차입니다.
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])

    # 검증 데이터에는 무작위 변형을 넣지 않아야 매번 공정하게 비교할 수 있습니다.
    valid_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])

    train_dataset = datasets.ImageFolder(DATA_DIR / "train", transform=train_transform)
    valid_dataset = datasets.ImageFolder(DATA_DIR / "valid", transform=valid_transform)

    if train_dataset.class_to_idx != valid_dataset.class_to_idx:
        raise ValueError("train과 valid의 클래스 폴더 구성이 서로 다릅니다.")

    loaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,  # Windows와 Jupyter에서도 안전하게 동작합니다.
        ),
        "valid": DataLoader(
            valid_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        ),
    }

    # 클래스별 이미지 수를 이용해 불균형 보정용 손실 가중치를 만듭니다.
    class_counts = [0] * len(train_dataset.classes)
    for _, label in train_dataset.samples:
        class_counts[label] += 1

    print("클래스 번호:", train_dataset.class_to_idx)
    print("학습 이미지 수:", dict(zip(train_dataset.classes, class_counts)))
    print(f"검증 이미지 수: {len(valid_dataset)}")

    return loaders, train_dataset.class_to_idx, class_counts


def build_model(num_classes: int) -> nn.Module:
    """ImageNet 사전학습 MobileNet의 마지막 분류 층을 교체합니다."""
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)

    # 처음에는 특징 추출기(features)를 얼려 이미 배운 필터를 보존합니다.
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    # MobileNetV3-Small의 마지막 Linear 층 입력 크기를 읽어 2클래스 층으로 교체합니다.
    input_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(input_features, num_classes)
    return model


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """데이터를 한 바퀴 처리하고 평균 loss와 accuracy를 반환합니다."""
    is_training = optimizer is not None
    model.train(is_training)
    # requires_grad=False인 블록의 BatchNorm 통계도 바뀌지 않게 평가 모드로 둡니다.
    # 2단계에서 해제한 마지막 3개 블록만 학습 모드를 유지합니다.
    if is_training:
        for block in model.features:
            if not any(parameter.requires_grad for parameter in block.parameters()):
                block.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    # 학습일 때만 기울기를 계산합니다. 검증에서는 메모리와 시간을 절약합니다.
    with torch.set_grad_enabled(is_training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_training:
                optimizer.zero_grad()

            logits = model(images)
            loss = loss_fn(logits, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


def train_stage(
    stage_name: str,
    model: nn.Module,
    loaders: dict[str, DataLoader],
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    class_to_idx: dict[str, int],
    best_valid_loss: float,
) -> float:
    """한 학습 단계를 실행하고 가장 좋은 체크포인트를 저장합니다."""
    print(f"\n===== {stage_name} =====")

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(
            model, loaders["train"], loss_fn, device, optimizer
        )
        valid_loss, valid_acc = run_epoch(
            model, loaders["valid"], loss_fn, device
        )

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.3f} | "
            f"valid loss {valid_loss:.4f}, acc {valid_acc:.3f}"
        )

        # 검증 loss가 가장 낮은 순간만 저장해 과적합된 마지막 모델을 피합니다.
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": class_to_idx,
                    "image_size": IMAGE_SIZE,
                    "model_name": "mobilenet_v3_small",
                    "valid_loss": valid_loss,
                    "valid_accuracy": valid_acc,
                },
                MODEL_PATH,
            )
            print(f"  -> 최고 모델 저장: {MODEL_PATH}")

    return best_valid_loss


def main() -> None:
    """분류기 학습 후 MobileNet 뒤쪽 층을 미세 조정합니다."""
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("사용 장치:", device)

    loaders, class_to_idx, class_counts = make_loaders()
    model = build_model(num_classes=len(class_to_idx)).to(device)

    # 이미지가 적은 클래스의 실수에 더 큰 벌점을 주도록 가중치를 계산합니다.
    total = sum(class_counts)
    class_weights = torch.tensor(
        [total / (len(class_counts) * count) for count in class_counts],
        dtype=torch.float32,
        device=device,
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    # 1단계: 새로 교체한 classifier만 빠르게 학습합니다.
    head_optimizer = torch.optim.Adam(
        model.classifier.parameters(), lr=1e-3
    )
    best_valid_loss = train_stage(
        "1단계: 분류기 학습",
        model,
        loaders,
        loss_fn,
        head_optimizer,
        device,
        HEAD_EPOCHS,
        class_to_idx,
        float("inf"),
    )

    # 1단계의 최고 가중치에서 2단계를 시작합니다.
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    # 2단계: features의 마지막 3개 블록만 풀어 직물 무늬에 맞게 조정합니다.
    for parameter in model.features[-3:].parameters():
        parameter.requires_grad = True

    # 사전학습 특징을 망가뜨리지 않도록 더 작은 학습률을 사용합니다.
    fine_tune_optimizer = torch.optim.Adam(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=1e-4,
    )
    train_stage(
        "2단계: 마지막 특징 블록 미세 조정",
        model,
        loaders,
        loss_fn,
        fine_tune_optimizer,
        device,
        FINE_TUNE_EPOCHS,
        class_to_idx,
        best_valid_loss,
    )

    print(f"\n학습 완료. 사용할 모델: {MODEL_PATH}")


if __name__ == "__main__":
    main()
