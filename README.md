# Leitor automático de formulários preenchidos à mão

Trabalho final da disciplina de Processamento Digital de Imagens — UTFPR, Câmpus Apucarana.

Pipeline que recebe a fotografia de um formulário impresso, corrige a perspectiva,
localiza os campos, segmenta os caracteres e os classifica, devolvendo os dados
em formato estruturado.

## Estado atual

| Etapa | Descrição | Situação |
|-------|-----------|----------|
| 1 | Pré-processamento (cinza, CLAHE, blur) | pronta |
| 2 | Detecção da folha (Canny, contornos, approxPolyDP) | pronta |
| 3 | Retificação por homografia | pronta |
| 4 | Binarização (Otsu, adaptativa média e gaussiana) | pronta |
| 5 | Localização da grade (morfologia + Hough) | pendente |
| 6 | Segmentação dos caracteres | pendente |
| 7 | Classificação (CNN, MLP, template matching) | pendente |
| 8 | Saída estruturada e métricas | pendente |

## Instalação

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

Validação das etapas 1 a 4 sobre um formulário sintético, gerado com perspectiva,
gradiente de iluminação e ruído:

```bash
python scripts/gerar_sintetico.py
python scripts/testar_etapas.py
```

Os resultados de cada etapa são gravados em `saidas/`. O erro médio de localização
dos vértices da folha no teste sintético fica em torno de 1,7 px.

Sobre uma imagem real:

```python
import cv2
from src import pipeline

r = pipeline.processar(cv2.imread('data/brutas/foto01.jpg'), metodo_bin='gauss')
cv2.imwrite('saidas/retificada.png', r['retificada'])
```

## Estrutura

```
src/        módulos do pipeline, um por grupo de etapas
scripts/    geração de dados sintéticos e testes manuais
data/       brutas/ (fotos, fora do versionamento) e rotulos/
notebooks/  experimentos e comparações
saidas/     resultados gerados (fora do versionamento)
```

## Base de imagens

25 a 30 fotos do mesmo formulário, variando ângulo, distância, iluminação e caneta,
com rótulos em `data/rotulos/`. As fotos ficam fora do versionamento pelo `.gitignore`.
