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
| 6 | Segmentação dos caracteres (componentes conexos) | pronta |
| 7 | Classificação (CNN, MLP, template matching) | pronta |
| 8 | Saída estruturada e métricas | pendente |

## Instalação

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # só CPU
pip install -r requirements.txt
```

A etapa 7 treina com o MNIST. Os arquivos ficam em `data/mnist/`, fora do
versionamento:

```bash
mkdir -p data/mnist && cd data/mnist
for f in train-images-idx3-ubyte train-labels-idx1-ubyte \
         t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -sSfLO "https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz"
done
cd ../..
python scripts/treinar_classificadores.py      # ~10 min em CPU; grava modelos/
```

## Uso

### Validação no formulário sintético

```bash
python scripts/gerar_sintetico.py
python scripts/testar_etapas.py 100        # etapas 1 a 6, 100 folhas por cenário
python scripts/avaliar_classificacao.py 100   # etapa 7 de ponta a ponta
```

O gerador fotografa o formulário em perspectiva, com gradiente de iluminação e
ruído, e devolve o gabarito: vértices da folha, caixas das células e caixa de
cada dígito. Há três tipos de dígito:

- **impresso:** os dígitos fixos do campo, numa fonte impressa;
- **fontes:** caligrafia simulada com fontes Hershey (tamanho, espessura,
  inclinação, posição livre na caixa, traços partidos), dígitos sorteados;
- **manuscrito:** escrita à mão real, com amostras do conjunto de *teste* do
  MNIST (que os classificadores não viram no treino) coladas nas caixas.

Nos dois últimos, 15% das caixas ficam em branco. As imagens de cada etapa
vão para `saidas/` (`etapa2_deteccao.png` a `etapa7_confusao.png`).

### Resultados das etapas 1 a 6 (100 folhas por cenário)

| Cenário | Grade completa | Vazia/preenchida correta | Caracteres com IoU ≥ 0,7 |
|---|---|---|---|
| Impresso | 100/100 | 1200/1200 | 1200/1200 |
| Fontes | 100/100 | 1200/1200 | 1044/1045 |
| Manuscrito | 97/100 | 1196/1197 | 1005/1012 |
| *Estresse:* impresso, 25 falhas nas linhas | 76/100 | 1162/1162 | 1156/1200 |
| *Estresse:* fontes, 25 falhas nas linhas | 76/100 | 1154/1154 | 992/1045 |
| *Estresse:* manuscrito, 25 falhas nas linhas | 51/100 | 1115/1118 | 917/1012 |

- **Etapas 2–3:** erro médio de 1,7 px na localização dos vértices da folha.
- **Etapa 5:** erro médio de ~0,8 px no centro das células. O IoU de ~0,85 com
  o gabarito reflete só a comparação do *interior* detectado com o retângulo
  traçado pelo centro da linha.
- **Etapa 6:** IoU médio de ~0,91 entre a caixa do caractere segmentado e a do
  dígito verdadeiro.
- No manuscrito real, 1197 das 1200 células são encontradas. As 3 perdidas são
  "7" cuja barra liga as duas paredes da caixa e vira linha da tabela (ver
  limitações da etapa 5).
- **Linhas com falhas** são um teste de estresse: 25 quadrados de 4×4 px apagados
  sobre as linhas, cerca de dois por célula. Quando várias falhas caem no mesmo
  lado, a célula se perde.

`testar_etapas.py` termina em `OK` se os três cenários sem falhas atingem os
limiares de `LIMIARES`: impresso e fontes exigem grade e vazia/preenchida
perfeitas, e o manuscrito real tolera 5% de folhas com alguma célula errada.

### Resultados da etapa 7 (100 folhas por cenário, pipeline completo)

| Classificador | MNIST teste | Impresso | Manuscrito | Fontes |
|---|---|---|---|---|
| Template matching | 94,3% | 98,1% | 92,7% | 78,1% |
| MLP | 98,6% | 99,8% | 97,8% | 90,3% |
| **CNN** | **99,3%** | **100%** | **98,8%** | **95,6%** |

Acurácia por dígito. A coluna MNIST é o conjunto de teste convertido para o
formato da etapa 6. As demais vêm do pipeline completo, da foto ao rótulo, e
contam como erro os dígitos perdidos nas etapas 5 e 6 (4 de 1012 no manuscrito).
Com a CNN, 388 dos 400 campos manuscritos (97%) saem com todos os dígitos certos.
Os erros restantes da CNN no manuscrito são dígitos ambíguos até para uma pessoa,
como um "9" aberto que parece "4" (`saidas/etapa7_erros_cnn_manuscrito.png`).

O cenário **fontes** mede outra coisa. Várias fontes Hershey desenham o "1" com
pé e o "0" cortado, convenções raras na escrita à mão e ausentes do MNIST.
Quase todos os erros vêm daí, e não da escrita em si.

Tempo por folha em CPU: etapa 5 ~36 ms, etapa 6 ~2 ms, etapa 7 com a CNN
~2 ms. O pipeline completo leva ~56 ms.

### Sobre uma imagem real

```python
import cv2
from src import classificacao, pipeline

cnn = classificacao.carregar('cnn')        # ou 'mlp', 'template'
r = pipeline.processar(cv2.imread('data/brutas/foto01.jpg'), classificador=cnn)

# r['caracteres'] tem uma lista por linha do formulario (um campo por linha);
# cada celula traz 'vazia', 'caixa' (na folha retificada), 'normalizado'
# (28x28), 'rotulo' e 'confianca'
for linha in r['caracteres']:
    print(''.join(str(c['rotulo']) for c in linha if not c['vazia']))
```

Sem `classificador`, o pipeline roda só até a etapa 6 e não importa o PyTorch.

## Etapa 5 — localização da grade

Implementada em `src/grade.py`, sobre a binária da folha retificada. Uma faixa
de 1% junto à borda é zerada antes, porque a homografia deixa ali resíduos do
fundo.

1. **Realce das linhas por morfologia, em duas passadas.** Abertura com
   elemento estruturante retangular horizontal e vertical: só sobrevivem traços
   mais longos que o kernel, isto é, as linhas da tabela. A primeira passada usa
   kernels proporcionais à folha (`larg/20` ≈ 40 px e `alt/24` ≈ 44 px) e serve só
   para medir o tamanho mediano das células. A segunda refaz a máscara com
   kernels de **90% do interior mediano** (≈ 47 × 52 px). Dígitos manuscritos
   reais ocupam quase toda a caixa, e com o kernel da primeira passada a barra
   de um "7" ou a haste de um "4" sobreviviam e cortavam a célula.
2. **Grade por `HoughLinesP`.** A abertura longa perde as linhas interrompidas,
   porque cada pedaço fica menor que o kernel. Por isso o Hough roda sobre uma
   abertura **curta** (1/3 do kernel da primeira passada), que preserva os
   fragmentos, e emenda lacunas de até 16 px. Ele só tapa falhas, então os
   segmentos passam por três filtros:
   - a até 10° da horizontal ou da vertical;
   - **ao menos uma ponta encostada numa linha perpendicular**, já que as linhas
     da tabela terminam em cantos;
   - **não atravessar o interior de uma célula que a máscara longa já fecha**,
     porque uma linha de verdade nunca passa por dentro de uma célula. Sem esse
     filtro, a lacuna do Hough emendava traços de dígitos reais com o cruzamento
     de uma linha. Em 40 folhas com manuscrito real, a máscara longa sozinha
     dava a grade completa em 40, e com esses segmentos falsos caía para 21.

   A grade final é a união dos segmentos redesenhados com a máscara longa,
   seguida de um fechamento 5×5 que sela frestas nos cantos. O fechamento é
   seguro aqui porque a grade já não contém dígitos.
3. **Células por `findContours` com `RETR_TREE`.** As células são os contornos
   *com pai* na hierarquia (os buracos dentro das caixas), filtrados por área,
   proporção e retangularidade. Isso descarta os vãos estreitos entre caixas
   vizinhas e o interior da moldura. Depois são agrupadas em linhas pelo centro
   vertical e ordenadas da esquerda para a direita.

**Como se chegou aqui.** Cada versão passou no teste da época e caiu no tipo de
dígito seguinte. Primeiro, um fechamento direcional *antes* da abertura emendava
as falhas nas linhas, mas também os traços dos dígitos: com as fontes Hershey, a
grade completa caiu para 0/30. Separar a abertura longa do Hough resolveu esse
caso. Com escrita real (MNIST), os traços longos e as emendas do Hough exigiram
o kernel adaptado à célula e o filtro de interior.

Limitações conhecidas. Um traço que encosta em duas paredes opostas da caixa é,
para a morfologia, indistinguível de uma linha da tabela. É o caso de um "7"
com a barra de parede a parede ou de um "1" que atravessa a caixa de cima a
baixo: a célula se divide ou encolhe. Um traço colado à parede pode se fundir
com ela e sumir da célula. Esses casos explicam as 3 folhas com erro no
manuscrito real. Uma correção possível, a avaliar com a base real, é usar a
regularidade das células (mesmo tamanho na linha) para fundir pedaços.

## Etapa 6 — segmentação dos caracteres

Implementada em `src/segmentacao.py`. Cada caixa do formulário recebe um único
caractere, então segmentar é separar esse caractere de tudo o que não é ele
dentro da célula:

1. **Componentes conexos** (`connectedComponentsWithStats`, vizinhança-8) no
   interior da célula, recortado 2 px para dentro das linhas.
2. **Ruído e resto de linha.** Componentes com menos de 0,4% da área da célula
   são descartados. Um componente inteiro numa faixa junto à borda (8% do lado)
   e comprido ao longo dela (≥ 60% do lado) é resto da linha da caixa e também
   sai. Um componente nessa faixa, mas curto, só entra por proximidade: costuma
   ser o pedaço de um dígito encostado na caixa.
3. **Agrupamento.** Parte-se do maior componente interno e incorporam-se os que
   estão a até 15% do lado da célula dele ou têm ao menos 30% da sua área. Assim
   um traço partido continua sendo um caractere só, e uma marca solta longe do
   dígito fica de fora.
4. **Célula vazia** quando a tinta restante é menor que 1% da área ou o maior
   lado do grupo é menor que 25% da altura da célula.
5. **Normalização para a etapa 7.** O caractere é reduzido para caber em 20×20,
   preservando a proporção, e centralizado pelo centro de massa numa imagem
   28×28, a mesma convenção do MNIST.

Limitação conhecida: a tinta de um dígito que invade a própria linha da caixa
não tem como ser separada da linha, então o caractere sai cortado naquele lado.
Isso explica a maior parte dos caracteres abaixo de IoU 0,7 na tabela acima,
quase sempre com a maior parte do dígito preservada.

## Etapa 7 — classificação

Implementada em `src/classificacao.py`. São três classificadores com a mesma
interface (`prever(lote) -> rotulos, confianca`), treinados com o MNIST por
`scripts/treinar_classificadores.py`:

- **Template matching:** `cv2.matchTemplate` com `TM_CCOEFF_NORMED`. Os modelos
  são 10 centroides por classe, obtidos por `cv2.kmeans` sobre as amostras de
  treino. A entrada é comparada com os 100 modelos, com tolerância de ±2 px de
  deslocamento, e a confiança é a maior correlação.
- **MLP:** 784-256-128-10, ReLU e dropout de 0,2.
- **CNN:** duas convoluções 3×3 (32 e 64 filtros) com batch norm, max pooling,
  dropout e duas camadas densas (128 e 10).

O treino usa Adam com agenda one-cycle por 10 épocas, em ~10 min na CPU. Os
modelos ficam em `modelos/`, fora do versionamento.

**Mesmo formato no treino e no uso.** Cada amostra do MNIST é ampliada,
binarizada e passada por `segmentacao.normalizar`, o mesmo caminho de um
caractere segmentado na etapa 6. O aumento de dados, refeito a cada época,
imita o que a etapa 6 entrega de uma foto: rotação de ±12°, cisalhamento,
proporção, espessura do traço (erosão e dilatação) e traços partidos.

As fotos reais (`data/brutas/`, ~350 dígitos) são poucas para treinar do zero.
Elas servem para medir o desempenho real e, se preciso, para um ajuste fino.

## Estrutura

```
src/        módulos do pipeline, um por grupo de etapas
scripts/    geração de dados sintéticos, treino e testes
data/       brutas/ (fotos), mnist/ (fora do versionamento) e rotulos/
modelos/    classificadores treinados (fora do versionamento)
notebooks/  experimentos e comparações
saidas/     resultados gerados (fora do versionamento)
```

## Base de imagens

25 a 30 fotos do mesmo formulário, variando ângulo, distância, iluminação e caneta,
com rótulos em `data/rotulos/`. As fotos ficam fora do versionamento pelo `.gitignore`.
