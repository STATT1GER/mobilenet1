"""학습 전에 Python 환경과 데이터 폴더를 점검합니다."""

from pathlib import Path

import torch
import torchvision
from PIL import Image

DATA_DIR = Path("data/processed")
SPLITS = ("train", "valid", "test")
CLASSES = ("OK", "FAIL")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def count_images(folder: Path) -> int:
    """폴더와 하위 폴더의 이미지 개수를 셉니다."""
    return sum(
        1
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def main() -> None:
    print("PyTorch 버전:", torch.__version__)
    print("torchvision 버전:", torchvision.__version__)
    print("GPU 사용 가능:", torch.cuda.is_available())
    print("사용 장치:", "cuda" if torch.cuda.is_available() else "cpu")

    if not DATA_DIR.exists():
        print("\n아직 data/processed가 없습니다.")
        print("먼저 python code/01_prepare_dataset.py 를 실행하세요.")
        return

    print("\n데이터 개수")
    for split_name in SPLITS:
        for class_name in CLASSES:
            folder = DATA_DIR / split_name / class_name
            count = count_images(folder) if folder.exists() else 0
            print(f"- {split_name:5s}/{class_name:4s}: {count:5d}장")
            if count == 0:
                raise ValueError(f"이미지가 없는 폴더입니다: {folder}")

    # 실제 이미지 한 장을 열어 손상 여부와 크기를 확인합니다.
    first_image = next((DATA_DIR / "train" / "OK").glob("*"))
    with Image.open(first_image) as image:
        print("\n샘플 이미지:", first_image)
        print("샘플 크기:", image.size)
        print("샘플 색상 모드:", image.mode)

    print("\n환경과 데이터 점검 완료")


if __name__ == "__main__":
    main()
