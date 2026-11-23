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
| 5 | Localização da grade (morfologia + Hough + contornos) | pronta |
| 6 | Segmentação dos caracteres | pendente |
| 7 | Classificação (CNN, MLP, template matching) | pendente |
| 8 | Saída estruturada e métricas | pendente |

## Instalação

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

Validação das etapas 1 a 5 sobre um formulário sintético, gerado com perspectiva,
gradiente de iluminação e ruído:

```bash
python scripts/gerar_sintetico.py
python scripts/testar_etapas.py        # semente 0, grava as imagens em saidas/
python scripts/testar_etapas.py 100    # resumo sobre 100 perspectivas/ruídos
```

Os resultados de cada etapa são gravados em `saidas/` (`etapa2_deteccao.png` a
`etapa5c_celulas.png`). Resultados atuais:

- **Etapas 2–3:** erro médio de localização dos vértices da folha de 1,7 px.
- **Etapa 5:** as 12 células do formulário (7 + 2 + 1 + 2, uma linha por campo)
  são encontradas em 100 de 100 sementes, sem falsos positivos, com erro médio
  de centro de 0,9 px. O mesmo vale com 25 falhas de 4×4 px abertas nas linhas
  da tabela, que simulam caneta ou impressora falhando. O IoU médio de 0,85
  reflete apenas a comparação do *interior* detectado com o retângulo
  traçado pelo centro da linha no gabarito.

Sobre uma imagem real:

```python
import cv2
from src import grade, pipeline

r = pipeline.processar(cv2.imread('data/brutas/foto01.jpg'), metodo_bin='gauss')
cv2.imwrite('saidas/retificada.png', r['retificada'])

# r['celulas'] e uma lista de linhas; cada linha, uma lista de caixas (x, y, w, h)
for i, linha in enumerate(r['celulas']):
    for j, caixa in enumerate(linha):
        roi = grade.recortar(r['binaria'], caixa)   # entrada da etapa 6
```

## Etapa 5 — localização da grade

Implementada em `src/grade.py`, sobre a binária da folha retificada:

1. **Realce das linhas por morfologia.** Abertura com elemento estruturante
   retangular horizontal (`larg/25` px) e vertical (`alt/30` px): só sobrevivem
   traços mais longos que o kernel, isto é, as linhas da tabela. Texto
   impresso, algarismos e ruído somem. Antes da abertura, um fechamento curto
   na mesma direção (1/4 do kernel) emenda falhas pequenas no traço. Sem ele, a
   abertura apagaria os pedaços menores que o kernel, e uma falha de 4 px viraria
   um buraco de dezenas de pixels. Uma faixa de 1% junto à borda é zerada antes,
   porque a homografia deixa ali resíduos do fundo.
2. **Grade por `HoughLinesP`.** Os segmentos quase horizontais ou verticais
   (tolerância de 10°) são redesenhados numa imagem limpa, prolongados 3 px
   em cada ponta para fechar os cantos. A grade final é a **união** desse desenho
   com a máscara realçada. O Hough sozinho às vezes deixa uma fresta num canto,
   e por ela o interior da célula "vaza" para o fundo (aconteceu em 1 de 20
   sementes antes da união).
3. **Células por `findContours` com `RETR_TREE`.** As células são os contornos
   *com pai* na hierarquia (os buracos dentro das caixas), filtrados por área,
   proporção e retangularidade. Isso descarta os vãos estreitos entre caixas
   vizinhas e o interior da moldura. Depois são agrupadas em linhas pelo centro
   vertical e ordenadas da esquerda para a direita.

Limitação conhecida: um traço manuscrito mais longo que o kernel sobrevive à
abertura. Se ele fica solto dentro da célula, não atrapalha: vira filho do buraco
na hierarquia e a caixa da célula não muda. Mas se encosta nas bordas de cima e
de baixo (um "1" que atravessa a caixa), divide a célula em duas, e as duas
passam nos filtros. Em teste sintético, a célula de TURMA virou duas caixas de 31
e 16 px de largura. Uma correção possível, a avaliar com a base real, é rejeitar
ou fundir caixas muito mais estreitas que a mediana da linha.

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
