from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from app.training.dataset import ClassificationSample, discover_classification_samples


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        result = train_classifier(
            crops_dir=args.crops_dir,
            output_path=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            image_size=args.image_size,
            learning_rate=args.lr,
            val_split=args.val_split,
            seed=args.seed,
            device_name=args.device,
        )
    except ImportError:
        print("PyTorch nao esta instalado. Rode `uv sync --extra dev --extra ml`.")
        return 2
    except Exception as exc:
        print(f"Erro no treino: {exc}")
        return 1

    print(f"Modelo salvo em: {result['output_path']}")
    print(f"Classes: {', '.join(result['class_names'])}")
    print(f"Melhor acuracia de validacao: {result['best_val_accuracy']:.4f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train-classifier")
    parser.add_argument("--crops-dir", default="data/crops")
    parser.add_argument("--output", default="data/models/glyph_classifier.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser


def train_classifier(
    crops_dir: str,
    output_path: str,
    epochs: int = 12,
    batch_size: int = 32,
    image_size: int = 64,
    learning_rate: float = 1e-3,
    val_split: float = 0.2,
    seed: int = 13,
    device_name: str = "auto",
) -> Dict[str, object]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, random_split

    samples = discover_classification_samples(crops_dir)
    class_names = sorted({sample.class_name for sample in samples})
    if len(class_names) < 2:
        raise ValueError("Sao necessarias pelo menos duas classes com recortes para treinar.")
    if len(samples) < len(class_names) * 2:
        raise ValueError("Poucos recortes para treino. Salve mais exemplos por classe.")

    label_by_class = {class_name: index for index, class_name in enumerate(class_names)}
    dataset = _TorchCropDataset(samples, label_by_class, image_size, Dataset)
    train_dataset, val_dataset = _split_dataset(dataset, val_split, seed, random_split, torch)

    generator = torch.Generator().manual_seed(seed)
    sampler = _balanced_sampler(train_dataset, label_by_class, samples, WeightedRandomSampler, torch)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        generator=generator if sampler is None else None,
    )
    val_loader = (
        DataLoader(val_dataset, batch_size=batch_size, shuffle=False) if len(val_dataset) else None
    )

    device = _choose_device(device_name, torch)
    model = build_tiny_glyph_classifier(nn, num_classes=len(class_names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(weight=_class_weights(samples, label_by_class, torch).to(device))

    best_val_accuracy = 0.0
    best_state = None
    history: List[Dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = _run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            torch=torch,
        )
        val_loss = 0.0
        val_accuracy = 0.0
        if val_loader is not None:
            val_loss, val_accuracy = _evaluate(model, val_loader, criterion, device, torch)
            if val_accuracy >= best_val_accuracy:
                best_val_accuracy = val_accuracy
                best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        else:
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}"
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state or model.state_dict(),
            "class_names": class_names,
            "image_size": image_size,
            "history": history,
            "architecture": "tiny_glyph_classifier_v1",
        },
        output,
    )
    return {
        "output_path": str(output),
        "class_names": class_names,
        "best_val_accuracy": best_val_accuracy,
        "history": history,
    }


def build_tiny_glyph_classifier(nn, num_classes: int):
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.classifier = nn.Linear(64, num_classes)

        def forward(self, inputs):
            features = self.features(inputs)
            return self.classifier(features.flatten(1))

    return Model()


class _TorchCropDataset:
    def __new__(
        cls,
        samples: List[ClassificationSample],
        label_by_class: Dict[str, int],
        image_size: int,
        dataset_base,
    ):
        class DatasetImpl(dataset_base):
            def __len__(self) -> int:
                return len(samples)

            def __getitem__(self, index: int):
                import torch

                sample = samples[index]
                tensor = load_image_tensor(sample.image_path, image_size, torch)
                return tensor, label_by_class[sample.class_name]

        return DatasetImpl()


def _split_dataset(dataset, val_split, seed, random_split, torch):
    if val_split <= 0:
        return dataset, []
    val_count = int(round(len(dataset) * val_split))
    val_count = max(1, min(len(dataset) - 1, val_count))
    train_count = len(dataset) - val_count
    return random_split(
        dataset,
        [train_count, val_count],
        generator=torch.Generator().manual_seed(seed),
    )


def _balanced_sampler(train_dataset, label_by_class, samples, weighted_random_sampler, torch):
    indices = list(getattr(train_dataset, "indices", range(len(samples))))
    if not indices:
        return None
    labels = [label_by_class[samples[index].class_name] for index in indices]
    counts: Dict[int, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    weights = [1.0 / float(counts[label]) for label in labels]
    return weighted_random_sampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(weights),
        replacement=True,
    )


def _class_weights(samples: Sequence[ClassificationSample], label_by_class, torch):
    counts = [0 for _class_name in label_by_class]
    for sample in samples:
        counts[label_by_class[sample.class_name]] += 1
    total = float(sum(counts))
    class_count = float(len(counts))
    weights = [total / max(1.0, class_count * float(count)) for count in counts]
    return torch.FloatTensor(weights)


def _run_epoch(model, loader, criterion, optimizer, device, torch) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        batch_size = int(labels.shape[0])
        total_loss += float(loss.item()) * batch_size
        total_correct += int((torch.argmax(logits, dim=1) == labels).sum().item())
        total_count += batch_size
    return _average(total_loss, total_count), _average(total_correct, total_count)


def _evaluate(model, loader, criterion, device, torch) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            logits = model(inputs)
            loss = criterion(logits, labels)
            batch_size = int(labels.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_correct += int((torch.argmax(logits, dim=1) == labels).sum().item())
            total_count += batch_size
    return _average(total_loss, total_count), _average(total_correct, total_count)


def load_image_tensor(image_or_path, image_size: int, torch):
    if isinstance(image_or_path, Image.Image):
        image = image_or_path.convert("L")
    else:
        image = Image.open(Path(image_or_path)).convert("L")
    image = image.resize((image_size, image_size), _resampling_bilinear())
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return torch.from_numpy(array).unsqueeze(0)


def _choose_device(device_name: str, torch):
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA foi solicitado, mas nao esta disponivel.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _average(value: float, count: int) -> float:
    return float(value / count) if count else 0.0


def _resampling_bilinear():
    resampling = getattr(Image, "Resampling", Image)
    return resampling.BILINEAR


if __name__ == "__main__":
    raise SystemExit(main())
