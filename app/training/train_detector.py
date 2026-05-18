from __future__ import annotations


def main() -> int:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError:
        print("PyTorch/TorchVision nao estao instalados. Instale com `python -m pip install -e .[ml]`.")
        return 2
    print("Treino do detector ainda nao foi implementado neste MVP.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
