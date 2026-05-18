# Glifo PDF Changer

Aplicativo desktop em Python para substituir glifos de xadrez em PDFs por letras ou simbolos configuraveis.

Esta implementacao entrega um MVP funcional baseado no plano em `IMPLEMENTATION_PLAN.md`:

- abrir e renderizar PDFs com PyMuPDF;
- selecionar manualmente regioes no PDF;
- substituir a regiao selecionada por texto usando redaction + overlay;
- detectar automaticamente simbolos Unicode de xadrez quando eles existem como texto extraivel;
- detectar visualmente glifos por template matching com OpenCV;
- exportar um novo PDF sem alterar o original;
- usar CLI para inspecionar, renderizar e aplicar substituicoes;
- manter pontos de extensao para OCR, OpenCV e PyTorch.

## Instalar dependencias

```bash
uv sync --extra dev
```

Dependencias de ML e OCR sao opcionais:

```bash
uv sync --extra dev --extra ml --extra ocr
```

## Rodar a interface grafica

A camada grafica tenta usar PySide6 primeiro. Se o PySide6 local estiver indisponivel ou quebrado, o app cai para PyQt6/PyQt5. No Python 3.8, o `pyproject.toml` prefere PyQt6 porque algumas builds do PySide6 podem falhar nesse runtime.

```bash
uv run python -m app.main
```

Tambem e possivel rodar pelo script instalado no ambiente do `uv`:

```bash
uv run glifo-pdf-changer
```

Na interface:

1. Abra um PDF.
2. Selecione uma area da pagina com o mouse.
3. Escolha a classe ou digite o texto substituto.
4. Clique em `Adicionar selecao`.
5. O recorte sera salvo automaticamente em `data/crops/<classe>/`.
6. Exporte para um novo PDF.

As classes representam somente a peca, sem diferenciar cor: `king`, `queen`, `rook`,
`bishop`, `knight` e `pawn`.

## CLI

Inspecionar um PDF:

```bash
uv run python -m app.cli inspect caminho/arquivo.pdf
```

Renderizar paginas:

```bash
uv run python -m app.cli render caminho/arquivo.pdf --dpi 200 --out data/rendered_pages
```

Detectar glifos Unicode extraiveis:

```bash
uv run python -m app.cli detect-text caminho/arquivo.pdf --out data/annotations/detections.json
```

Detectar glifos por templates visuais:

```bash
uv run python -m app.cli detect-template caminho/arquivo.pdf --templates data/templates --dpi 300 --threshold 0.85 --out data/annotations/detections.json
```

Detectar glifos com o classificador treinado:

```bash
uv run glifo-pdf-cli detect-model caminho/arquivo.pdf --model data/models/glyph_classifier.pt --dpi 300 --confidence 0.80 --out data/annotations/detections.json
```

Por padrao, `detect-model` usa os caracteres extraidos do PDF, ignora candidatos dentro de
diagramas/tabuleiros e procura glifos nas linhas de texto. Para alterar esse comportamento, use
`--board-mode include` ou `--board-mode all`.

Antes de treinar um modelo para uso automatico, gere exemplos negativos de texto comum. Isso cria a
classe `background`, necessaria para o modelo rejeitar letras normais:

```bash
uv run glifo-pdf-cli mine-negatives --max-samples 1200
uv run glifo-pdf-cli train-classifier --crops-dir data/crops --output data/models/glyph_classifier.pt --epochs 100
```

Os templates podem ficar diretamente na pasta, por exemplo `knight.png`, ou em subpastas por classe,
por exemplo `data/templates/knight/amostra_01.png`. Nomes antigos como `white_knight.png`
continuam aceitos e sao normalizados para `knight`.

Ver resumo dos recortes salvos para treino:

```bash
uv run python -m app.cli dataset-summary
```

Aplicar uma substituicao manual:

```bash
uv run python -m app.cli replace input.pdf output.pdf --operation "0,72,72,90,90,N"
```

Ou aplicar a partir de JSON:

```bash
uv run python -m app.cli replace input.pdf output.pdf --operations-json data/annotations/detections.json
```

## Testes

```bash
uv run pytest
```

## Treinar classificador

Depois de salvar recortes suficientes na GUI, instale as dependencias de ML:

```bash
uv sync --extra dev --extra ml
```

Treine o classificador:

```bash
uv run glifo-pdf-cli train-classifier --crops-dir data/crops --output data/models/glyph_classifier.pt --epochs 20
```

O treino espera recortes organizados em subpastas por classe, como `data/crops/knight/*.png`.

## Estado atual

Pronto:

- base PySide6;
- nucleo PyMuPDF;
- substituicao manual;
- salvamento automatico de recortes para dataset;
- deteccao textual de simbolos Unicode;
- deteccao visual por template matching;
- treino inicial de classificador PyTorch a partir dos recortes;
- CLI;
- testes de coordenadas, mapeamento e exportacao PDF.

Ainda como extensao:

- detector visual robusto treinado;
- OCR com docTR/Tesseract integrado a GUI;
- raster rebuild completo.
