"""원본 직물 이미지를 학습용 정사각형 패치로 나눕니다.

입력 폴더
- data/raw/NODefect_images: 정상(OK) 원본 이미지
- data/raw/Defect_images: 불량(FAIL) 원본 이미지

출력 폴더
- data/processed/{train,valid,test}/{OK,FAIL}
"""

from pathlib import Path
import random

from PIL import Image

# 실행 위치는 이 실습 가이드 폴더의 최상위로 가정합니다.
RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")
SEED = 42
TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

# 원본 이미지 한 장에서 겹치는 패치를 여러 장 만들 수 있습니다.
# 1.0이면 모든 패치를 저장하고, 0.3이면 약 30%만 저장합니다.
PATCH_KEEP_RATIO = 0.30

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def find_images(folder: Path) -> list[Path]:
    """하위 폴더를 포함해 지원하는 이미지 파일을 찾습니다."""
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def split_source_images(files: list[Path], rng: random.Random) -> dict[str, list[Path]]:
    """원본 이미지 단위로 train/valid/test를 나눕니다.

    패치를 만든 뒤 나누면 같은 원본에서 나온 비슷한 패치가 학습과 평가에
    동시에 들어갈 수 있습니다. 이를 데이터 누수라고 하므로 원본부터 나눕니다.
    """
    files = files.copy()
    rng.shuffle(files)

    # 클래스마다 세 그룹이 비지 않도록 valid와 test에 최소 1장을 배정합니다.
    valid_count = max(1, round(len(files) * VALID_RATIO))
    test_count = max(1, round(len(files) * (1.0 - TRAIN_RATIO - VALID_RATIO)))
    train_count = len(files) - valid_count - test_count
    valid_end = train_count + valid_count

    return {
        "train": files[:train_count],
        "valid": files[train_count:valid_end],
        "test": files[valid_end:],
    }


def save_square_patches(
    source_files: list[Path],
    output_folder: Path,
    rng: random.Random,
) -> int:
    """가로로 긴 원본 이미지를 높이×높이 정사각형 패치로 저장합니다."""
    output_folder.mkdir(parents=True, exist_ok=True)
    saved_count = 0

    for source_index, image_path in enumerate(source_files):
        # Pillow를 사용하면 이미지를 처음부터 RGB 순서로 읽을 수 있습니다.
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            width, height = image.size

            # 세로가 더 긴 이미지는 이 방식으로 정사각형 패치를 만들 수 없습니다.
            if width < height:
                print(f"[건너뜀] 가로가 세로보다 짧음: {image_path}")
                continue

            # 높이의 절반만큼 이동하므로 이웃한 패치가 50% 겹칩니다.
            step = max(1, height // 2)
            x_positions = range(0, width - height + 1, step)

            for patch_index, x in enumerate(x_positions):
                # 고정된 난수 생성기를 사용하므로 다시 실행해도 같은 패치를 고릅니다.
                if rng.random() > PATCH_KEEP_RATIO:
                    continue

                patch = image.crop((x, 0, x + height, height))
                output_name = f"source_{source_index:04d}_patch_{patch_index:03d}.png"
                patch.save(output_folder / output_name)
                saved_count += 1

    return saved_count


def main() -> None:
    """두 클래스의 원본을 분할하고 패치를 생성합니다."""
    class_sources = {
        "OK": RAW_DIR / "NODefect_images",
        "FAIL": RAW_DIR / "Defect_images",
    }

    # 입력 폴더가 없을 때 조용히 끝내지 않고 정확한 해결 방법을 알려줍니다.
    missing = [str(path) for path in class_sources.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "다음 입력 폴더가 없습니다: " + ", ".join(missing)
        )
    # 이전 실행 결과가 섞이면 데이터 개수와 평가를 신뢰할 수 없으므로 중단합니다.
    if OUTPUT_DIR.exists() and any(path.is_file() for path in OUTPUT_DIR.rglob("*")):
        raise FileExistsError(
            f"{OUTPUT_DIR}에 이전 결과가 있습니다. 폴더를 다른 곳으로 옮기거나 "
            "내용을 확인한 뒤 비우고 다시 실행하세요."
        )

    rng = random.Random(SEED)

    for class_name, source_folder in class_sources.items():
        source_files = find_images(source_folder)
        if len(source_files) < 3:
            raise ValueError(
                f"{source_folder}에 이미지가 {len(source_files)}장뿐입니다. "
                "train/valid/test 분할을 위해 클래스마다 최소 3장이 필요합니다."
            )

        split_files = split_source_images(source_files, rng)
        print(f"\n[{class_name}] 원본 이미지: {len(source_files)}장")

        for split_name, files in split_files.items():
            output_folder = OUTPUT_DIR / split_name / class_name
            patch_count = save_square_patches(files, output_folder, rng)
            if patch_count == 0:
                raise RuntimeError(
                    f"{output_folder}에 저장된 패치가 없습니다. "
                    "PATCH_KEEP_RATIO를 높이거나 원본 이미지를 추가하세요."
                )
            print(
                f"  {split_name:5s}: 원본 {len(files):4d}장 -> 패치 {patch_count:5d}장"
            )

    print("\n완료: data/processed 폴더를 확인하세요.")


if __name__ == "__main__":
    main()
