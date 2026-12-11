from pathlib import Path


import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation


MODEL_ID = (
    "EPFL-ECEO/"
    "segformer-b5-finetuned-coralscapesv2-1024-1024-95_class"
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

_IMAGE_PROCESSOR = None
_MODEL = None
_DEVICE = None


def _load_model():
    """Загрузить модель один раз и повторно использовать её в текущей сессии."""
    global _IMAGE_PROCESSOR, _MODEL, _DEVICE

    if _MODEL is None:
        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Загружаю CoralWatch на устройстве: {_DEVICE} ...")
        _IMAGE_PROCESSOR = AutoImageProcessor.from_pretrained(MODEL_ID)
        _MODEL = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID)
        _MODEL.to(_DEVICE)
        _MODEL.eval()
        print("Модель готова к работе.")

    return _IMAGE_PROCESSOR, _MODEL, _DEVICE


def _get_state_classes(model):
    """Получить ID классов, относящихся к трём состояниям кораллов."""
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    alive = [k for k, v in id2label.items() if "alive" in v.lower()]
    bleached = [k for k, v in id2label.items() if "bleached" in v.lower()]
    dead = [k for k, v in id2label.items() if "dead" in v.lower()]
    return id2label, alive, bleached, dead


def _predict(image, processor, model, device):
    """Получить итоговую сегментационную маску для изображения."""
    inputs = processor(images=image, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)

    logits = F.interpolate(
        outputs.logits,
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=False,
    )
    return logits.argmax(dim=1)[0].cpu().numpy()


def _measure_states(predicted_mask, alive_classes, bleached_classes, dead_classes):
    """Подсчитать количество пикселей и доли каждого состояния."""
    alive_pixels = int(np.isin(predicted_mask, alive_classes).sum())
    bleached_pixels = int(np.isin(predicted_mask, bleached_classes).sum())
    dead_pixels = int(np.isin(predicted_mask, dead_classes).sum())
    total = alive_pixels + bleached_pixels + dead_pixels

    if total:
        alive_pct = alive_pixels / total * 100
        bleached_pct = bleached_pixels / total * 100
        dead_pct = dead_pixels / total * 100
    else:
        alive_pct = bleached_pct = dead_pct = 0.0

    return {
        "alive_percent": alive_pct,
        "bleached_percent": bleached_pct,
        "dead_percent": dead_pct,
        "alive_pixels": alive_pixels,
        "bleached_pixels": bleached_pixels,
        "dead_pixels": dead_pixels,
        "total_state_pixels": total,
    }


def _make_state_mask(predicted_mask, alive_classes, bleached_classes, dead_classes):
    """Создать маску только с тремя состояниями кораллов."""
    state_mask = np.zeros_like(predicted_mask, dtype=np.uint8)
    state_mask[np.isin(predicted_mask, alive_classes)] = 1
    state_mask[np.isin(predicted_mask, bleached_classes)] = 2
    state_mask[np.isin(predicted_mask, dead_classes)] = 3
    return state_mask


def _dominant_state(metrics):
    """Вернуть состояние с наибольшим количеством пикселей.

    Если ни одно из трёх состояний не обнаружено, вернуть 'unknown'.
    При равенстве максимумов выбирается первое состояние в порядке:
    alive, bleached, dead.
    """
    states = {
        "alive": metrics["alive_pixels"],
        "bleached": metrics["bleached_pixels"],
        "dead": metrics["dead_pixels"],
    }

    if sum(states.values()) == 0:
        return "unknown"

    return max(states, key=states.get)


def analyze_image(image_path, show=True, save_path=None):
    """Проанализировать одно изображение и вернуть метрики и маски."""
    processor, model, device = _load_model()

    if isinstance(image_path, Image.Image):
        image = image_path.convert("RGB")
        image_name = "PIL image"
    else:
        image_path = Path(image_path)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        image_name = image_path.name

    predicted_mask = _predict(image, processor, model, device)
    id2label, alive_classes, bleached_classes, dead_classes = _get_state_classes(model)

    metrics = _measure_states(
        predicted_mask, alive_classes, bleached_classes, dead_classes
    )
    dominant_state = _dominant_state(metrics)
    state_mask = _make_state_mask(
        predicted_mask, alive_classes, bleached_classes, dead_classes
    )

    print(f"\n===== CoralWatch: {image_name} =====")
    if metrics["total_state_pixels"]:
        print(
            f"Живые кораллы:         {metrics['alive_percent']:.2f}% "
            f"({metrics['alive_pixels']:,} пикс.)"
        )
        print(
            f"Обесцвеченные кораллы: {metrics['bleached_percent']:.2f}% "
            f"({metrics['bleached_pixels']:,} пикс.)"
        )
        print(
            f"Мёртвые кораллы:       {metrics['dead_percent']:.2f}% "
            f"({metrics['dead_pixels']:,} пикс.)"
        )
        print(f"Преобладающее состояние: {dominant_state}")
        print(
            "Всего пикселей в трёх группах состояний: "
            f"{metrics['total_state_pixels']:,}"
        )
    else:
        print("Кораллы с распознанным состоянием не обнаружены.")
        print("Преобладающее состояние: unknown")

    if show or save_path is not None:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        axes[0].imshow(image)
        axes[0].set_title("Исходное изображение")

        axes[1].imshow(
            predicted_mask,
            cmap="nipy_spectral",
            vmin=0,
            vmax=max(id2label),
        )
        axes[1].set_title("Полная маска SegFormer")

        axes[2].imshow(
            state_mask,
            cmap=ListedColormap(["black", "green", "yellow", "red"]),
            vmin=0,
            vmax=3,
        )
        axes[2].set_title("Состояние кораллов")

        legend = [
            Patch(facecolor="green", label="Живые"),
            Patch(facecolor="yellow", label="Обесцвеченные"),
            Patch(facecolor="red", label="Мёртвые"),
            Patch(facecolor="black", label="Остальные классы"),
        ]
        axes[2].legend(
            handles=legend,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=2,
            fontsize=8,
        )

        for ax in axes:
            ax.axis("off")

        plt.tight_layout()

        if save_path is not None:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Визуализация сохранена: {save_path}")

        if show:
            plt.show()
        else:
            plt.close(fig)

    return {
        **metrics,
        "dominant_state": dominant_state,
        "image": image_name,
        "predicted_mask": predicted_mask,
        "state_mask": state_mask,
    }


def analyze_dataset(
    folder_path,
    recursive=False,
    csv_path="coralwatch_results.csv",
    on_error="raise",
):
    """Обработать изображения в папке и вернуть pandas DataFrame.

    Для каждого изображения рассчитываются доли и количество пикселей
    трёх состояний, а также определяется dominant_state:
    'alive', 'bleached', 'dead' или 'unknown'.

    recursive:
        True — искать изображения также во вложенных папках.

    csv_path:
        Путь для сохранения CSV. Если None, CSV не сохраняется.

    on_error:
        'raise' — остановить обработку при ошибке;
        'continue' — пропустить файл с ошибкой и продолжить.
    """
    if on_error not in {"raise", "continue"}:
        raise ValueError("on_error должен быть 'raise' или 'continue'")

    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        raise NotADirectoryError(f"Папка не найдена: {folder}")

    pattern = "**/*" if recursive else "*"
    image_paths = sorted(
        p
        for p in folder.glob(pattern)
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        raise ValueError(f"В папке не найдены изображения: {folder}")

    processor, model, device = _load_model()
    _, alive_classes, bleached_classes, dead_classes = _get_state_classes(model)

    rows = []
    print(f"Найдено изображений: {len(image_paths)}. Начинаю обработку...")

    for index, path in enumerate(image_paths, start=1):
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")

            predicted_mask = _predict(image, processor, model, device)
            metrics = _measure_states(
                predicted_mask,
                alive_classes,
                bleached_classes,
                dead_classes,
            )
            dominant_state = _dominant_state(metrics)

            rows.append(
                {
                    "image": str(path.relative_to(folder)),
                    **metrics,
                    "dominant_state": dominant_state,
                }
            )

            print(
                f"[{index}/{len(image_paths)}] {path.name}: "
                f"преобладающее состояние = {dominant_state}"
            )

        except Exception as exc:
            if on_error == "raise":
                raise RuntimeError(
                    f"Ошибка при обработке {path.name}: {exc}"
                ) from exc

            print(f"[{index}/{len(image_paths)}] Пропускаю {path.name}: {exc}")

    results = pd.DataFrame(rows)

    if csv_path is not None:
        results.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"\nТаблица сохранена: {csv_path}")

    if not results.empty:
        print("\nРаспределение изображений по преобладающему состоянию:")
        print(results["dominant_state"].value_counts().to_string())

    print(f"\nГотово. Успешно обработано: {len(results)} из {len(image_paths)}")
    return results

