# Plano de Implementacao - Glifo PDF Changer

## Objetivo

Criar um aplicativo desktop em Python para abrir PDFs de xadrez, detectar glifos de pecas e simbolos, substituir esses glifos por letras ou simbolos configuraveis e exportar um novo PDF revisado.

O fluxo completo deve cobrir:

- importacao e diagnostico do PDF;
- criacao e anotacao de dataset;
- treinamento de modelo para reconhecer glifos;
- inferencia automatica nas paginas;
- revisao visual pelo usuario;
- substituicao no PDF original ou geracao de PDF rasterizado;
- exportacao em lote.

## Stack Recomendada

### Interface grafica

Usar PySide6 / Qt for Python.

Motivos:

- biblioteca moderna, madura e multiplataforma;
- compatibilidade natural com aplicacoes desktop complexas;
- suporte a widgets, threads, progresso, modelos de dados e visualizacao;
- suporte ao modulo QtPdf para visualizacao de PDFs;
- integra bem com PyTorch, OpenCV, PyMuPDF e bibliotecas de OCR.

Componentes principais:

- `QMainWindow` para a janela principal;
- `QPdfDocument` e `QPdfView` para visualizacao de PDF quando suficiente;
- viewer customizado com `QGraphicsView` quando for necessario desenhar caixas, overlays e anotacoes;
- `QThread` ou `QRunnable/QThreadPool` para treino, OCR e processamento em lote;
- `QSettings` para preferencias do usuario.

### PDF

Usar PyMuPDF (`fitz`) como biblioteca principal.

Responsabilidades:

- abrir e inspecionar PDFs;
- renderizar paginas em imagem;
- extrair texto, blocos, palavras, fontes e coordenadas;
- aplicar redactions;
- inserir texto ou simbolos substitutos;
- salvar o PDF final.

Bibliotecas complementares:

- `pypdf` ou `pikepdf` apenas se for necessario inspecionar baixo nivel de objetos PDF;
- `fontTools` para analisar fontes embutidas ou gerar datasets sinteticos a partir de fontes de xadrez.

### Visao computacional e treinamento

Usar PyTorch + TorchVision.

Responsabilidades:

- treinar classificador de glifos;
- treinar detector de objetos para localizar glifos em paginas renderizadas;
- executar inferencia em CPU ou GPU;
- exportar checkpoints e metadados do modelo.

Usar OpenCV para:

- binarizacao;
- remocao de ruido;
- segmentacao por contornos;
- template matching no MVP;
- pre-processamento antes da inferencia.

### OCR

Usar uma abordagem hibrida:

- docTR com backend PyTorch para OCR moderno em paginas escaneadas;
- OCRmyPDF/Tesseract como fallback para adicionar camada OCR pesquisavel em PDFs escaneados;
- OCR opcional, pois o objetivo principal e substituir glifos, nao transcrever o documento inteiro.

## Modos de Operacao

### 1. PDF digital com glifos extraiveis

Quando o PDF contem texto real e fontes embutidas:

1. Extrair texto e metadados de fonte com PyMuPDF.
2. Identificar trechos usando fonte de xadrez ou caracteres suspeitos.
3. Mapear caractere/fonte/glifo para a substituicao desejada.
4. Aplicar redaction somente na area do glifo.
5. Inserir letra ou simbolo substituto.

Esse e o modo mais limpo, pois preserva melhor o PDF original.

### 2. PDF digital com fonte embaralhada

Quando a extracao de texto retorna caracteres errados:

1. Renderizar a pagina em alta resolucao.
2. Detectar visualmente os glifos.
3. Converter coordenadas da imagem para coordenadas PDF.
4. Substituir por overlay ou redaction + texto.

### 3. PDF escaneado

Quando o PDF e imagem:

1. Renderizar ou extrair a imagem da pagina.
2. Rodar pre-processamento de imagem.
3. Detectar glifos com modelo visual.
4. Opcionalmente rodar OCR para contexto textual.
5. Gerar PDF final rasterizado ou com overlays vetoriais.

### 4. PDF misto

Combinar os modos anteriores por pagina ou por regiao.

## Arquitetura de Pastas

```text
glifo_pdf_changer/
  app/
    main.py
    ui/
      main_window.py
      pdf_viewer.py
      annotation_view.py
      training_panel.py
      review_panel.py
      settings_dialog.py
    pdf/
      document.py
      renderer.py
      extractor.py
      writer.py
      coordinates.py
    vision/
      preprocessing.py
      template_matching.py
      detector.py
      classifier.py
      inference.py
      postprocess.py
    training/
      dataset.py
      synthetic.py
      train_classifier.py
      train_detector.py
      evaluate.py
      export_model.py
    ocr/
      doctr_engine.py
      tesseract_engine.py
      ocrmypdf_runner.py
    replacement/
      mapping.py
      redaction.py
      overlay.py
      raster_rebuild.py
    config/
      default_mapping.json
      model_profiles.json
    assets/
      fonts/
      icons/
  data/
    raw_pdfs/
    rendered_pages/
    annotations/
    synthetic/
    models/
    exports/
  tests/
  pyproject.toml
  README.md
```

## Modelo de Dados

### Configuracao de substituicao

Arquivo: `app/config/default_mapping.json`

```json
{
  "white_king": "K",
  "white_queen": "Q",
  "white_rook": "R",
  "white_bishop": "B",
  "white_knight": "N",
  "white_pawn": "P",
  "black_king": "k",
  "black_queen": "q",
  "black_rook": "r",
  "black_bishop": "b",
  "black_knight": "n",
  "black_pawn": "p"
}
```

### Resultado de deteccao

```json
{
  "page_index": 0,
  "bbox_image": [120, 340, 18, 21],
  "bbox_pdf": [72.2, 210.5, 83.0, 223.1],
  "class_name": "white_knight",
  "confidence": 0.982,
  "replacement": "N",
  "source": "detector"
}
```

### Anotacao de treino

Preferir COCO ou YOLO. Para o projeto, COCO e mais flexivel.

```json
{
  "images": [
    {
      "id": 1,
      "file_name": "page_001.png",
      "width": 2480,
      "height": 3508
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 4,
      "bbox": [100, 200, 20, 25],
      "area": 500,
      "iscrowd": 0
    }
  ],
  "categories": [
    { "id": 1, "name": "white_king" },
    { "id": 2, "name": "white_queen" }
  ]
}
```

## Fluxo do Aplicativo

### 1. Abrir PDF

1. Usuario seleciona um PDF.
2. App carrega metadados com PyMuPDF.
3. App detecta numero de paginas, tamanho, rotacao, texto extraivel e imagens.
4. App renderiza miniaturas.
5. App classifica o PDF como digital, escaneado ou misto.

### 2. Diagnosticar glifos

1. Extrair palavras e blocos de texto.
2. Listar fontes usadas no PDF.
3. Procurar fontes suspeitas: chess, figurine, alpha, merida, diagram, symbol.
4. Renderizar amostras de areas suspeitas.
5. Sugerir modo de processamento:
   - modo fonte/texto;
   - modo visao computacional;
   - modo hibrido.

### 3. Configurar substituicoes

1. Usuario escolhe perfil:
   - SAN em ingles: K, Q, R, B, N;
   - portugues: R, D, T, B, C, P;
   - Unicode: ♔, ♕, ♖, ♗, ♘, ♙;
   - customizado.
2. Usuario define fonte, tamanho, cor e alinhamento.
3. App salva o perfil em JSON.

### 4. Detectar glifos

1. Renderizar paginas na resolucao configurada.
2. Executar pipeline escolhido:
   - template matching;
   - segmentacao + classificador;
   - detector PyTorch;
   - OCR/contexto quando necessario.
3. Aplicar pos-processamento:
   - non-maximum suppression;
   - filtro por confianca;
   - filtro por tamanho esperado;
   - filtro por regiao, se o usuario limitar o processamento.
4. Converter coordenadas da imagem para coordenadas PDF.

### 5. Revisar

1. Exibir pagina original com caixas de deteccao.
2. Exibir substituicao prevista.
3. Permitir:
   - aceitar;
   - rejeitar;
   - alterar classe;
   - alterar texto substituto;
   - ajustar caixa;
   - aplicar mesma correcao em casos similares.
4. Salvar correcoes como novos exemplos de treino.

### 6. Aplicar substituicoes

Modos:

1. Redaction + texto:
   - remover area do glifo;
   - preencher fundo;
   - inserir substituto.
2. Overlay:
   - inserir substituto por cima;
   - nao remove o conteudo original.
3. Raster rebuild:
   - renderizar pagina inteira;
   - substituir pixels;
   - montar novo PDF.
4. Content stream avancado:
   - alterar mapeamento ou operadores de texto quando viavel.

O modo padrao deve ser redaction + texto, com preview obrigatorio.

### 7. Exportar

1. Salvar novo PDF em `data/exports/`.
2. Preservar o original.
3. Gerar relatorio:
   - paginas processadas;
   - total de glifos detectados;
   - total substituido;
   - total rejeitado;
   - confianca media;
   - erros.

## Treinamento

### Classes iniciais

```text
white_king
white_queen
white_rook
white_bishop
white_knight
white_pawn
black_king
black_queen
black_rook
black_bishop
black_knight
black_pawn
```

Classes futuras:

```text
check
mate
castling_kingside
castling_queenside
annotation_good_move
annotation_bad_move
diagram_marker
arrow
```

### Dataset sintetico

Gerar imagens a partir de fontes de xadrez conhecidas.

Variacoes:

- tamanho da fonte;
- peso;
- anti-aliasing;
- blur;
- compressao;
- ruido;
- rotacao leve;
- fundo branco, cinza ou amarelado;
- diferentes DPIs;
- proximidade com texto comum.

Objetivo: criar grande volume inicial para pre-treino.

### Dataset real

Criar uma ferramenta de anotacao dentro do app:

1. Abrir PDF.
2. Renderizar pagina.
3. Usuario desenha bbox em volta do glifo.
4. Usuario escolhe classe.
5. App salva bbox, pagina, fonte, zoom e imagem.
6. App permite revisar anotacoes.

Separacao recomendada:

- 70% treino;
- 15% validacao;
- 15% teste.

Separar por documento, nao apenas por pagina, para evitar vazamento de estilo.

### Estrategia de modelo

#### MVP

Usar OpenCV:

- template matching por glifo;
- contornos para candidatos;
- classificador simples opcional.

Vantagens:

- rapido de implementar;
- bom para fontes consistentes;
- facil de depurar.

Limites:

- menos robusto com baixa qualidade;
- sensivel a tamanho, escala e ruido.

#### Versao robusta

Usar detector PyTorch/TorchVision.

Opcoes:

- Faster R-CNN para boa precisao;
- RetinaNet para equilibrio entre velocidade e precisao;
- modelo customizado leve para glifos pequenos.

Fluxo:

1. Carregar dataset COCO.
2. Aplicar augmentations.
3. Treinar detector.
4. Avaliar mAP e matriz de confusao.
5. Salvar checkpoint.
6. Rodar inferencia no app.

#### Classificador auxiliar

Quando a segmentacao por contornos localizar candidatos:

1. Recortar cada candidato.
2. Normalizar para tamanho fixo, por exemplo 32x32 ou 64x64.
3. Classificar com CNN pequena.
4. Rejeitar baixa confianca.

Essa abordagem pode ser mais simples que um detector completo para PDFs bem segmentados.

### Metricas

Medir:

- precisao por classe;
- recall por classe;
- F1 por classe;
- mAP para deteccao;
- falso positivo por pagina;
- falso negativo por pagina;
- tempo medio por pagina;
- taxa de correcoes manuais.

Critico:

- minimizar falso positivo, pois substituir um caractere errado danifica o PDF;
- permitir revisao antes de aplicar alteracoes destrutivas.

## Conversao de Coordenadas

O app precisa converter caixas da imagem renderizada para coordenadas PDF.

Dados:

- dimensao da pagina PDF em pontos;
- dimensao da imagem renderizada em pixels;
- DPI usado na renderizacao;
- rotacao da pagina.

Formula base:

```text
x_pdf = x_pixel * page_width_pdf / image_width_pixels
y_pdf = y_pixel * page_height_pdf / image_height_pixels
w_pdf = w_pixel * page_width_pdf / image_width_pixels
h_pdf = h_pixel * page_height_pdf / image_height_pixels
```

A origem e o eixo Y precisam ser tratados conforme o sistema usado pelo PyMuPDF. Criar testes especificos para validar caixas no topo, meio e rodape da pagina.

## Substituicao Visual

### Ajuste do texto substituto

Para cada deteccao:

1. Calcular caixa PDF.
2. Expandir caixa por margem pequena configuravel.
3. Aplicar redaction com preenchimento do fundo.
4. Inserir texto no centro da caixa.
5. Ajustar tamanho da fonte para caber.
6. Usar fonte configuravel.

### Fundo

Em PDFs limpos, usar branco.

Em paginas escaneadas:

- estimar cor do fundo ao redor da caixa;
- preencher com cor media;
- se necessario, usar patch local ou raster rebuild.

### Fonte de saida

Opcoes:

- Helvetica padrao para letras;
- fonte Unicode com suporte a simbolos de xadrez;
- fonte customizada escolhida pelo usuario.

## Interface

### Janela principal

Areas:

- barra superior com abrir, salvar, exportar e executar;
- painel esquerdo com paginas;
- centro com viewer;
- painel direito com deteccoes, mapeamento e configuracoes;
- barra inferior com progresso e logs.

### Viewer

Recursos:

- zoom;
- pan;
- pagina anterior/proxima;
- alternar original/substituido;
- mostrar/ocultar caixas;
- selecionar deteccao;
- editar caixa manualmente.

### Painel de deteccoes

Campos:

- classe;
- substituicao;
- confianca;
- pagina;
- status: pendente, aceito, rejeitado, corrigido.

### Painel de treinamento

Recursos:

- selecionar dataset;
- escolher modelo;
- configurar epocas, batch size, learning rate;
- iniciar/parar treino;
- ver metricas;
- abrir matriz de confusao;
- exportar modelo.

### Preferencias

Configuracoes:

- DPI de renderizacao;
- dispositivo: CPU/GPU;
- threshold de confianca;
- modo de substituicao;
- fonte e tamanho;
- pasta de exportacao;
- perfil de mapeamento.

## CLI Complementar

Mesmo com GUI, criar comandos para automacao.

Exemplos:

```bash
python -m app.cli inspect input.pdf
python -m app.cli render input.pdf --dpi 300 --out data/rendered_pages
python -m app.cli train --dataset data/annotations --out data/models/model.pt
python -m app.cli replace input.pdf output.pdf --model data/models/model.pt --mapping app/config/default_mapping.json
```

## Roadmap

### Fase 1 - Base do projeto

Entregas:

- criar estrutura de pastas;
- configurar `pyproject.toml`;
- criar app PySide6 minimo;
- abrir PDF;
- renderizar pagina;
- navegar paginas;
- salvar logs.

Aceite:

- usuario abre um PDF e visualiza as paginas no app.

### Fase 2 - Substituicao manual

Entregas:

- permitir selecionar uma area da pagina;
- escolher texto substituto;
- aplicar redaction + insert_textbox;
- exportar novo PDF.

Aceite:

- usuario substitui manualmente um glifo e exporta PDF preservando tamanho da pagina.

### Fase 3 - Anotacao de dataset

Entregas:

- ferramenta de bbox;
- lista de classes;
- salvamento em COCO;
- revisao de anotacoes;
- exportacao de recortes.

Aceite:

- usuario cria dataset real a partir de PDFs.

### Fase 4 - Dataset sintetico

Entregas:

- renderizador de glifos a partir de fontes;
- augmentations;
- geracao de COCO ou dataset de classificacao;
- preview das amostras.

Aceite:

- app gera centenas ou milhares de exemplos por classe.

### Fase 5 - MVP de deteccao

Entregas:

- template matching com OpenCV;
- filtros por tamanho e confianca;
- conversao de coordenadas;
- revisao visual.

Aceite:

- app detecta glifos em PDFs com fonte consistente.

### Fase 6 - Treinamento PyTorch

Entregas:

- dataset loader;
- treino de classificador ou detector;
- validacao;
- exportacao de checkpoint;
- inferencia no app.

Aceite:

- modelo reconhece glifos reais com metricas registradas.

### Fase 7 - Pipeline automatico

Entregas:

- processar todas as paginas;
- revisar deteccoes;
- aplicar substituicoes em lote;
- exportar PDF final;
- gerar relatorio.

Aceite:

- usuario processa um livro ou artigo inteiro com revisao antes da exportacao.

### Fase 8 - OCR e PDFs escaneados

Entregas:

- integrar docTR;
- integrar OCRmyPDF/Tesseract como fallback;
- detectar tipo de pagina;
- suportar raster rebuild.

Aceite:

- app processa PDF escaneado com deteccao visual.

### Fase 9 - Empacotamento

Entregas:

- empacotar com PyInstaller ou ferramenta equivalente;
- incluir modelos;
- verificar dependencias de sistema;
- criar instalador ou build portavel.

Aceite:

- app roda fora do ambiente de desenvolvimento.

## Testes

### Testes unitarios

- conversao de coordenadas imagem/PDF;
- leitura de mapeamento;
- serializacao de anotacoes;
- filtros de deteccao;
- ajuste de texto dentro de bbox.

### Testes de integracao

- abrir PDF;
- renderizar pagina;
- aplicar substituicao;
- salvar PDF;
- reabrir PDF exportado;
- comparar dimensoes e numero de paginas.

### Testes visuais

- snapshot de pagina original;
- snapshot de pagina processada;
- diferenca visual limitada as regioes esperadas.

### PDFs de validacao

Manter um conjunto pequeno:

- PDF digital com fonte de xadrez;
- PDF com fonte embaralhada;
- PDF escaneado;
- PDF misto;
- PDF com diagramas;
- PDF com figurines inline em notacao;
- PDF de baixa resolucao.

## Riscos e Mitigacoes

### Falso positivo

Risco: substituir caractere comum como se fosse glifo.

Mitigacao:

- threshold conservador;
- revisao obrigatoria;
- filtros por fonte, tamanho e contexto;
- nao aplicar substituicao destrutiva sem confirmacao.

### Coordenadas incorretas

Risco: redaction apagar texto vizinho.

Mitigacao:

- testes de coordenadas;
- margem pequena configuravel;
- preview antes de aplicar;
- undo no estado de revisao.

### PDF com fundo irregular

Risco: caixa branca visivel em PDF escaneado.

Mitigacao:

- estimar cor local;
- usar raster rebuild;
- permitir ajuste manual.

### Fontes customizadas

Risco: extracao textual inutil ou inconsistente.

Mitigacao:

- modo visual independente da extracao textual;
- dataset real por documento;
- perfis por fonte.

### Performance

Risco: processamento lento em PDFs grandes.

Mitigacao:

- cache de paginas renderizadas;
- processamento em lote com threads;
- inferencia em GPU quando disponivel;
- renderizar apenas paginas selecionadas durante revisao.

## Dependencias Iniciais

Exemplo de dependencias para `pyproject.toml`:

```toml
[project]
dependencies = [
  "PySide6",
  "PyMuPDF",
  "opencv-python",
  "numpy",
  "Pillow",
  "torch",
  "torchvision",
  "fonttools",
  "pydantic",
  "rich"
]
```

Dependencias opcionais:

```toml
[project.optional-dependencies]
ocr = [
  "python-doctr[torch,viz]",
  "ocrmypdf",
  "pytesseract"
]
dev = [
  "pytest",
  "pytest-qt",
  "ruff",
  "mypy"
]
```

## Criterios de Pronto

O projeto pode ser considerado funcional quando:

- abre PDFs no app;
- permite substituicao manual;
- gera dataset de anotacoes;
- treina ou carrega um modelo;
- detecta glifos automaticamente;
- permite revisao humana;
- exporta PDF final sem alterar o original;
- registra relatorio de processamento;
- possui testes para coordenadas e exportacao.

## Decisao Recomendada

Comecar pelo MVP manual com PySide6 + PyMuPDF. Em seguida, adicionar template matching com OpenCV para deteccao semi-automatica. Depois que houver dataset real suficiente, treinar o modelo PyTorch para substituir o pipeline baseado apenas em templates.

Essa ordem reduz risco tecnico, permite validar rapidamente a qualidade da substituicao no PDF e cria dados reais para o treinamento posterior.
