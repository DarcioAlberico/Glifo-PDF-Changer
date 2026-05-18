from __future__ import annotations

import sys


def main() -> int:
    try:
        from app.ui.main_window import run
    except ImportError as exc:
        print(
            "Nao foi possivel iniciar a interface grafica. "
            "Verifique se PySide6 esta instalado.\n"
            f"Erro: {exc}",
            file=sys.stderr,
        )
        return 2
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
