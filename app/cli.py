from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List, Optional, Union

import fitz

from app.models import Detection, ReplacementOperation, rect_from_sequence
from app.pdf.extractor import detect_unicode_glyphs, inspect_pdf
from app.pdf.renderer import render_page_to_file
from app.replacement.mapping import load_mapping
from app.replacement.redaction import apply_replacements
from app.training.dataset import summarize_classification_dataset
from app.training.negative_samples import mine_negative_text_crops
from app.training.train_classifier import train_classifier
from app.vision.inference import detect_model_glyphs, detect_template_glyphs, detect_text_model_glyphs
from app.vision.text_glyph_map import build_text_glyph_rules, save_text_glyph_rules


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="glifo-pdf-cli")
    subparsers = parser.add_subparsers(required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Inspeciona estrutura basica do PDF.")
    inspect_parser.add_argument("pdf")
    inspect_parser.set_defaults(func=_cmd_inspect)

    render_parser = subparsers.add_parser("render", help="Renderiza paginas do PDF como PNG.")
    render_parser.add_argument("pdf")
    render_parser.add_argument("--out", default="data/rendered_pages")
    render_parser.add_argument("--dpi", type=int, default=180)
    render_parser.add_argument("--pages", default=None, help="Lista 0-based, exemplo: 0,1,4")
    render_parser.set_defaults(func=_cmd_render)

    detect_parser = subparsers.add_parser(
        "detect-text",
        help="Detecta simbolos Unicode de xadrez quando extraiveis como texto.",
    )
    detect_parser.add_argument("pdf")
    detect_parser.add_argument("--mapping", default=None)
    detect_parser.add_argument("--out", default=None)
    detect_parser.set_defaults(func=_cmd_detect_text)

    template_parser = subparsers.add_parser(
        "detect-template",
        help="Detecta glifos visualmente usando templates OpenCV.",
    )
    template_parser.add_argument("pdf")
    template_parser.add_argument("--templates", required=True, help="Arquivo ou pasta de templates.")
    template_parser.add_argument("--mapping", default=None)
    template_parser.add_argument("--out", default=None)
    template_parser.add_argument("--dpi", type=int, default=300)
    template_parser.add_argument("--threshold", type=float, default=0.85)
    template_parser.add_argument("--pages", default=None, help="Lista 0-based, exemplo: 0,1,4")
    template_parser.set_defaults(func=_cmd_detect_template)

    model_parser = subparsers.add_parser(
        "detect-model",
        help="Detecta glifos visualmente usando o classificador treinado.",
    )
    model_parser.add_argument("pdf")
    model_parser.add_argument("--model", default="data/models/glyph_classifier.pt")
    model_parser.add_argument("--mapping", default=None)
    model_parser.add_argument("--out", default=None)
    model_parser.add_argument("--dpi", type=int, default=300)
    model_parser.add_argument("--confidence", type=float, default=0.95)
    model_parser.add_argument("--min-size", type=int, default=16)
    model_parser.add_argument("--max-size", type=int, default=140)
    model_parser.add_argument("--padding", type=int, default=4)
    model_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    model_parser.add_argument(
        "--candidate-mode",
        choices=["text", "image"],
        default="text",
        help="text usa caracteres extraidos do PDF; image usa componentes visuais.",
    )
    model_parser.add_argument(
        "--board-mode",
        choices=["exclude", "include", "all"],
        default="exclude",
        help="Como tratar candidatos em diagramas: exclude ignora tabuleiros.",
    )
    model_parser.add_argument("--rules", default="data/models/text_glyph_rules.json")
    model_parser.add_argument(
        "--no-model-validation",
        action="store_true",
        help="No modo text, desliga o veto de background do classificador PyTorch.",
    )
    model_parser.add_argument("--pages", default=None, help="Lista 0-based, exemplo: 0,1,4")
    model_parser.set_defaults(func=_cmd_detect_model)

    rules_parser = subparsers.add_parser(
        "build-text-rules",
        help="Cria whitelist fonte+caractere a partir dos recortes manuais.",
    )
    rules_parser.add_argument("--annotations", default="data/annotations/crops.json")
    rules_parser.add_argument("--output", default="data/models/text_glyph_rules.json")
    rules_parser.add_argument("--min-count", type=int, default=2)
    rules_parser.add_argument("--min-purity", type=float, default=0.7)
    rules_parser.set_defaults(func=_cmd_build_text_rules)

    negatives_parser = subparsers.add_parser(
        "mine-negatives",
        help="Gera recortes negativos de letras/texto para treinar a classe background.",
    )
    negatives_parser.add_argument("--annotations", default="data/annotations/crops.json")
    negatives_parser.add_argument("--output-dir", default="data/crops/background")
    negatives_parser.add_argument("--max-samples", type=int, default=1200)
    negatives_parser.add_argument("--dpi", type=int, default=300)
    negatives_parser.add_argument("--padding", type=int, default=2)
    negatives_parser.set_defaults(func=_cmd_mine_negatives)

    dataset_parser = subparsers.add_parser(
        "dataset-summary",
        help="Resume os recortes salvos para treino de classificacao.",
    )
    dataset_parser.add_argument("--crops-dir", default="data/crops")
    dataset_parser.add_argument("--annotations", default="data/annotations/crops.json")
    dataset_parser.set_defaults(func=_cmd_dataset_summary)

    train_parser = subparsers.add_parser(
        "train-classifier",
        help="Treina um classificador PyTorch a partir dos recortes salvos.",
    )
    train_parser.add_argument("--crops-dir", default="data/crops")
    train_parser.add_argument("--output", default="data/models/glyph_classifier.pt")
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--image-size", type=int, default=64)
    train_parser.add_argument("--lr", type=float, default=1e-3)
    train_parser.add_argument("--val-split", type=float, default=0.2)
    train_parser.add_argument("--seed", type=int, default=13)
    train_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    train_parser.set_defaults(func=_cmd_train_classifier)

    replace_parser = subparsers.add_parser("replace", help="Aplica substituicoes no PDF.")
    replace_parser.add_argument("input_pdf")
    replace_parser.add_argument("output_pdf")
    replace_parser.add_argument(
        "--operation",
        action="append",
        default=[],
        help='Operacao "page,x0,y0,x1,y1,text". Pode repetir.',
    )
    replace_parser.add_argument("--operations-json", default=None)
    replace_parser.add_argument("--mode", choices=["redaction", "overlay"], default="redaction")
    replace_parser.add_argument("--margin", type=float, default=0.5)
    replace_parser.set_defaults(func=_cmd_replace)

    return parser


def _cmd_inspect(args: argparse.Namespace) -> int:
    print(json.dumps(inspect_pdf(args.pdf), indent=2, ensure_ascii=False))
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    pdf_path = Path(args.pdf)
    out_dir = Path(args.out)
    with fitz.open(pdf_path) as document:
        pages = _parse_pages(args.pages, document.page_count)
        for page_index in pages:
            output = out_dir / f"{pdf_path.stem}_page_{page_index + 1:04d}.png"
            render_page_to_file(document, page_index, output, dpi=args.dpi)
            print(output)
    return 0


def _cmd_detect_text(args: argparse.Namespace) -> int:
    mapping = load_mapping(args.mapping)
    detections = detect_unicode_glyphs(args.pdf, mapping=mapping)
    _write_detections(detections, args.out)
    return 0


def _cmd_detect_template(args: argparse.Namespace) -> int:
    mapping = load_mapping(args.mapping)
    with fitz.open(args.pdf) as document:
        pages = _parse_pages(args.pages, document.page_count)
    detections = detect_template_glyphs(
        args.pdf,
        template_dir=args.templates,
        mapping=mapping,
        dpi=args.dpi,
        threshold=args.threshold,
        pages=pages,
    )
    _write_detections(detections, args.out)
    return 0


def _cmd_detect_model(args: argparse.Namespace) -> int:
    mapping = load_mapping(args.mapping)
    with fitz.open(args.pdf) as document:
        pages = _parse_pages(args.pages, document.page_count)
    try:
        if args.candidate_mode == "text":
            detections = detect_text_model_glyphs(
                args.pdf,
                model_path=args.model,
                mapping=mapping,
                dpi=args.dpi,
                pages=pages,
                confidence_threshold=args.confidence,
                padding=args.padding,
                device_name=args.device,
                board_mode=args.board_mode,
                rules_path=args.rules,
                validate_with_model=not args.no_model_validation,
            )
        else:
            detections = detect_model_glyphs(
                args.pdf,
                model_path=args.model,
                mapping=mapping,
                dpi=args.dpi,
                pages=pages,
                confidence_threshold=args.confidence,
                min_size=args.min_size,
                max_size=args.max_size,
                padding=args.padding,
                device_name=args.device,
                board_mode=args.board_mode,
            )
    except ImportError:
        print("PyTorch nao esta instalado. Rode `uv sync --extra dev --extra ml`.")
        return 2
    except Exception as exc:
        print(f"Erro na deteccao por modelo: {exc}")
        return 1
    _write_detections(detections, args.out)
    return 0


def _cmd_mine_negatives(args: argparse.Namespace) -> int:
    result = mine_negative_text_crops(
        annotations_path=args.annotations,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        dpi=args.dpi,
        padding=args.padding,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _cmd_build_text_rules(args: argparse.Namespace) -> int:
    rules = build_text_glyph_rules(
        annotations_path=args.annotations,
        min_count=args.min_count,
        min_purity=args.min_purity,
    )
    output = save_text_glyph_rules(rules, args.output)
    print(json.dumps({"output": str(output), "rules": len(rules)}, indent=2, ensure_ascii=False))
    return 0


def _cmd_dataset_summary(args: argparse.Namespace) -> int:
    summary = summarize_classification_dataset(
        crops_dir=args.crops_dir,
        annotations_path=args.annotations,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_train_classifier(args: argparse.Namespace) -> int:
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

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _write_detections(detections: List[Detection], output_path: Optional[str]) -> None:
    payload = [detection.to_dict() for detection in detections]
    if output_path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(output)
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))


def _cmd_replace(args: argparse.Namespace) -> int:
    operations: List[ReplacementOperation] = []
    for operation_text in args.operation:
        operations.append(_parse_operation(operation_text, mode=args.mode))
    if args.operations_json:
        operations.extend(_load_operations_json(args.operations_json, mode=args.mode))
    if not operations:
        raise SystemExit("Nenhuma operacao informada. Use --operation ou --operations-json.")
    output = apply_replacements(args.input_pdf, args.output_pdf, operations, margin=args.margin)
    print(output)
    return 0


def _parse_pages(raw: Optional[str], page_count: int) -> List[int]:
    if raw is None:
        return list(range(page_count))
    pages = []
    for item in raw.split(","):
        if not item.strip():
            continue
        page_index = int(item)
        if page_index < 0 or page_index >= page_count:
            raise ValueError(f"Pagina fora do intervalo: {page_index}")
        pages.append(page_index)
    return pages


def _parse_operation(raw: str, mode: str) -> ReplacementOperation:
    parts = raw.split(",", 5)
    if len(parts) != 6:
        raise ValueError('Operacao invalida. Use "page,x0,y0,x1,y1,text".')
    page_index = int(parts[0])
    rect = rect_from_sequence([float(value) for value in parts[1:5]])
    return ReplacementOperation(
        page_index=page_index,
        bbox_pdf=rect,
        replacement_text=parts[5],
        mode=mode,
    )


def _load_operations_json(path: Union[str, Path], mode: str) -> List[ReplacementOperation]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("O JSON de operacoes deve ser uma lista.")
    operations: List[ReplacementOperation] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        if "replacement_text" in item:
            operation = ReplacementOperation.from_dict(item)
        else:
            operation = ReplacementOperation.from_detection(Detection.from_dict(item))
        operation.mode = mode
        operations.append(operation)
    return operations


if __name__ == "__main__":
    raise SystemExit(main())
