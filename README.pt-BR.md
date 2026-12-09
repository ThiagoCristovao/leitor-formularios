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
| 8 | Saída estruturada (JSON) e métricas | pronta |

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
```

O campo **TURMA** é uma letra, lida por uma CNN treinada com o EMNIST Letters
(A–Z manuscritas, 124 800 amostras). Do arquivo do NIST (~560 MB) só são
usados os arquivos `emnist-letters-*`:

```bash
mkdir -p data/emnist && cd data/emnist
curl -sSfLO https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip
unzip -j gzip.zip 'gzip/emnist-letters-*' && rm gzip.zip
cd ../..
python scripts/treinar_classificadores.py      # ~20 min em CPU; grava modelos/
```

| Classificador | Teste (limpo) | Teste com aumento |
|---|---|---|
| CNN de dígitos (MNIST) | 99,3% | 98,4% |
| CNN de letras (EMNIST Letters) | 94,1% | 92,1% |

O alfabeto de cada campo fica em `saida.ALFABETOS`. Por padrão, a TURMA aceita
A–Z. Para aceitar só as turmas que existem, troque o valor por, por exemplo,
`'AB'`: a CNN de letras passa a escolher a mais provável entre elas. As bases
sintéticas continuam com dígitos em todos os campos (`saida.ALFABETOS_SINTETICO`).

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
| Template matching | 93,8% | 91,8% | 93,2% | 76,1% |
| MLP | 98,5% | 100% | 97,1% | 92,5% |
| **CNN** | **99,2%** | **100%** | **98,9%** | **94,4%** |

Números com o aumento de dados do "1" com perninha (ver *Resultados na base
real*). Antes dele, a CNN dava 99,3% / 100% / 98,8% / 95,6%. A maior mudança
foi no template matching impresso, que caiu de 98,1% para 91,8%.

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

### Fotos reais: detecção da folha e orientação

Nas primeiras 30 fotos reais, a etapa 2 original (Canny + contornos) achou a
folha em só 2. A borda do papel se emenda com o que está em volta (roupa,
outras folhas, sombras), e o contorno externo deixa de ser um quadrilátero.
Quando o Canny falha, o pipeline agora segmenta a folha pelo brilho
(`folha.detectar_folha_brilho`): Otsu, abertura e fechamento, maior
componente claro, fecho convexo e quadrilátero. O resultado diz qual dos dois
métodos achou a folha (`'deteccao'`).

A homografia não sabe qual lado da folha é o topo, e várias fotos estavam
deitadas. Depois da retificação, `pipeline._orientar` testa as rotações
possíveis e fica com a que faz a grade casar com o layout. A `H` devolvida já
inclui esse giro.

Com isso, a folha é achada em 29 das 30 fotos e a grade sai completa em 23.
As falhas são sombras fortes cruzando a folha, folhas cortadas pela borda da
foto e uma foto sem contraste com o fundo. Na base sintética, as etapas 1 a 6
dão exatamente os mesmos números de antes (o Canny continua achando todas as
folhas). Ressalva: o método por brilho foi escolhido olhando essas mesmas 30
fotos.

### Lendo fotos

```bash
python scripts/ler_formulario.py foto1.jpg foto2.jpg --saida leitura.json --visualizar saidas/leituras
```

Para cada foto, a saída traz, por campo, o valor lido, as caixas (com `_` nas
caixas em branco), a confiança de cada dígito e se o campo precisa de revisão,
com os motivos:

```json
"MATRICULA": {
  "valor": "3246666", "caixas": "3246_666", "confianca": 0.5088,
  "digitos": [{"rotulo": 3, "confianca": 1.0, "caixa": [354, 207, 26, 33]}, ...,
              null, {"rotulo": 6, "confianca": 0.5088, "caixa": [609, 211, 49, 28]}, ...],
  "revisar": true,
  "motivos": ["8 caixas detectadas, 7 esperadas", "confianca 0.51 na caixa 6",
              "caixa em branco entre digitos"]
}
```

(Saída real de uma folha sintética. A verdade era `3246066`: um traço do "0"
dividiu a célula em duas, que saíram como `_` e `6`. O campo foi para revisão
por três motivos.)

`--visualizar` grava a folha retificada com as leituras desenhadas: verde para
campo aceito, vermelho para revisar. Em Python:

```python
import cv2
from src import classificacao, pipeline, saida

cnn = classificacao.carregar('cnn')        # ou 'mlp', 'template'
r = pipeline.processar(cv2.imread('data/brutas/foto01.jpg'), classificador=cnn)
campos = saida.estruturar(r, classificador=cnn)['campos']
```

Sem `classificador`, o pipeline roda só até a etapa 6 e não importa o PyTorch.

### Formulário para impressão

[`formulario/formulario_a4.pdf`](formulario/formulario_a4.pdf) é o formulário
em branco, em A4. Ele tem os mesmos campos, caixas e proporções do sintético,
na escala de 0,27 mm por pixel, com caixas de 14,9 × 16,2 mm e ~14 mm de
margem. Imprima em **tamanho real** (100%, sem "ajustar à página"), em papel
branco. Para fotografar, apoie a folha numa superfície escura e deixe as quatro
bordas visíveis: a etapa 2 encontra a folha pelo contraste com o fundo. Para
regerar o PDF:

```bash
python scripts/gerar_formulario.py          # --png grava também uma prévia
```

Validei o formulário preenchendo o PDF rasterizado com dígitos do MNIST de teste
e simulando a foto (perspectiva, iluminação irregular, ruído):

| resolução da folha | folhas | grade completa | campos certos | revisar | aceitos certos |
|---|---|---|---|---|---|
| 150 dpi | 100 | 99 | 97,0% | 8,3% | 99,5% |
| 300 dpi | 60 | 60 | 93,8% | 16,2% | 98,0% |

A folha em branco sai com as 12 caixas encontradas e os 4 campos marcados como
"campo em branco".

**Ponto a medir com as fotos reais.** A 300 dpi, que é a resolução de uma foto
de celular retificada, o bloco fixo de 35 px da binarização adaptativa (etapa
4) deixa oco o miolo de um traço grosso. O MNIST ampliado tem traço de ~1,4 mm,
mais grosso que uma esferográfica, e um "1" oco é lido como "8". Retificar numa
largura fixa de 800 px não resolveu de forma clara. O ajuste certo depende da
espessura das canetas reais e deve ser feito com a base real.

### Rotulando as fotos

Com as fotos em `data/brutas/`:

```bash
python scripts/rotular.py                  # abre http://127.0.0.1:8765/
```

A ferramenta abre no navegador uma página local. Para cada foto, ela mostra a
folha retificada e, por campo, o recorte de cada caixa com o dígito lido pela
CNN e a confiança. O campo já vem preenchido com a leitura, e as caixas de
confiança baixa ficam em laranja. Corrija o que estiver errado e aperte
**Enter**: o rótulo é gravado e a página passa para a próxima foto sem rótulo.

- Se a folha não for detectada, os campos vêm vazios. Clique na folha para
  abrir a foto original e ler os valores nela.
- A cada gravação, o CSV é relido e só a linha da foto é trocada. Dá para
  parar e continuar depois, e para editar o arquivo em paralelo.

**Viés de confirmação.** Com a sugestão, um erro da CNN que passe despercebido
vira rótulo, e a CNN é depois medida contra ele. Confira todos os recortes, não
só os destacados. Para uma base de teste sem esse viés, rotule com
`--sem-sugestao`, que deixa os campos vazios e esconde a leitura.

### Medindo na base real

Os rótulos vão em `data/rotulos/rotulos.csv`, com uma linha por foto de
`data/brutas/`, um caractere por caixa e `_` para caixa em branco:

```
arquivo,MATRICULA,IDADE,TURMA,NOTA
foto01.jpg,2368072,23,7,95
foto02.jpg,1940553,19,3,8_
```

Se editar o CSV numa planilha, formate as colunas como **texto**. Senão, a
planilha apaga zeros à esquerda (`0078660` vira `78660`). Depois:

```bash
python scripts/avaliar_base.py
```

O script imprime as métricas da etapa 8 para os três classificadores e sugere
o limiar de confiança. Também grava a curva `saidas/etapa8_cobertura.png` e o
detalhe de cada campo em `saidas/etapa8_relatorio.json`. Os limiares em uso
(`saida.LIMIARES`) vêm do sintético e **devem ser recalibrados com a base real**.

### Resultados na base real (30 fotos)

As 30 fotos foram tiradas com celulares e enviadas pelo WhatsApp (575 × 1280 px),
com iluminação, ângulo, caneta e tamanho de escrita variados. Os rótulos foram
feitos com `--sem-sugestao`. Para separar ajuste de medição, uma foto a cada
três, em ordem de nome, ficou para **ajuste** (10 fotos) e as outras 20 para
**teste**.

Em 23 das 30 fotos, a grade sai completa. Nas outras, a folha não é achada
(1 foto), uma sombra forte cruza a folha (3) ou a folha está cortada pela
borda da foto ou ganha uma caixa espúria (3). Nessas 7 fotos, só 25% dos
campos saem certos.

A primeira medição mostrou dois erros sistemáticos, e dois ajustes foram
feitos a partir dela:

- **"1" com perninha.** A escrita brasileira põe no "1" um traço de entrada
  que desce do topo para a esquerda. O MNIST quase não tem esse "1", e a CNN o
  lia como "4" ou "7". O aumento de dados agora desenha esse traço em metade
  dos "1" do treino (`classificacao.com_perninha`). Uma segunda versão, com
  perninhas mais curtas e grossas, piorou as fotos de ajuste e foi descartada.
- **Dígitos pequenos.** Quem escreve pequeno ocupa ~23% da altura da caixa, e
  a etapa 6 exigia 25%. O limite caiu para 12%. As caixas vazias reais ficam
  sem tinta nenhuma depois do filtro de componentes, então não houve falso
  positivo, e a etapa 6 sintética deu os mesmos números de antes.

CNN, nas 20 fotos de teste:

| | Antes | Depois |
|---|---|---|
| Campos certos | 73,8% | 77,5% |
| Caixas certas, nas folhas com grade completa | 180/192 (93,8%) | 185/192 (96,4%) |
| Campos marcados para revisão | 46,2% | 40,0% |
| Campos errados aceitos sem revisão | 2,5% | 1,2% |

Na TURMA (letras), 20 de 21 caixas lidas certas. O erro foi um "A" minúsculo,
lido como "L".

Ressalvas:

- Os dois ajustes vieram de erros vistos em todas as 30 fotos, antes da
  divisão. Os dígitos pequenos, por exemplo, estavam todos no grupo de teste.
  O "depois" é, portanto, otimista.
- O erro que sobra é quase todo o "1" com perninha curta lido como "4" (5 de
  7 erros no teste). Aumento de dados sintético não resolveu. O caminho seria
  treinar com "1" reais, o que exige mais fotos rotuladas, fora do conjunto de
  teste.
- Com 20 fotos (~190 caixas), a margem de erro da acurácia por caixa é de
  cerca de ±3 pontos. O limiar de confiança (0,97) não foi recalibrado: 10
  fotos de ajuste (40 campos) são poucas para isso.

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
   vizinhas e o interior da moldura. Depois são agrupadas em linhas por
   sobreposição vertical e ordenadas da esquerda para a direita. Comparar faixas
   verticais, e não centros, mantém na linha uma célula que saiu encolhida.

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

**Comparação detalhada:** `notebooks/comparacao_classificadores.ipynb`, salvo
já executado. Ele cobre custo, MNIST teste com teste de McNemar, robustez a
rotação, espessura e traços partidos, o pipeline completo nos três cenários,
a confiança como critério de revisão, a etapa 8 e uma galeria de discordâncias.
Para reexecutar, ~3 min em CPU, é preciso o `ipykernel` no `.venv`.

As fotos reais (`data/brutas/`, ~350 dígitos) são poucas para treinar do zero.
Elas servem para medir o desempenho real e, se preciso, para um ajuste fino.

## Etapa 8 — saída estruturada e métricas

Implementada em `src/saida.py`.

**Linhas → campos.** O layout do formulário (`saida.LAYOUT`) lista os campos de
cima para baixo com o número de caixas de cada um. As linhas detectadas são
associadas aos campos por programação dinâmica, como numa distância de edição:
casar uma linha com um campo custa a diferença no número de caixas, e pular uma
linha espúria ou um campo não encontrado custa o seu número de caixas. Assim,
uma linha a mais ou a menos não desloca todos os campos seguintes.

**Revisão.** Um campo é marcado para revisão, com o motivo, quando:
- não foi encontrado, ou tem um número de caixas diferente do layout;
- algum dígito tem confiança abaixo do limiar do classificador;
- há caixa em branco entre dígitos (`23_8`);
- está inteiro em branco. Num cadastro, isso quase sempre é um dígito que as
  etapas 5 e 6 perderam, como um "1" colado à parede da caixa.

**Métricas** (`saida.comparar` e `saida.agregar`):
- acurácia por campo (todos os dígitos certos) e por caixa (posição a posição,
  incluindo as em branco);
- CER, a distância de edição sobre o total de caracteres;
- fração de campos para revisão e acurácia dos aceitos;
- **erros não sinalizados**: campos errados aceitos sem revisão, o número que
  importa quando o sistema confia nas leituras aceitas;
- fração dos erros que a revisão pega;
- curva de **cobertura × acurácia** por limiar de confiança.

### Resultados no sintético (300 folhas manuscritas, 1200 campos)

Duas bases exportadas com `gerar_sintetico.py --base`, como JPEG, cada uma com
escrita real do MNIST teste e brancos só no fim dos campos. A primeira
(sementes 1000–1299) foi usada para escolher os limiares e a segunda
(5000–5299) para verificá-los:

| Base de teste | Campo certo | CER | Revisar | Acerto dos aceitos | Erro não sinalizado | Erros pegos |
|---|---|---|---|---|---|---|
| Template (limiar 0,91) | 82,5% | 6,8% | 92,9% | 100% | 0,0% | 100% |
| MLP (0,98) | 93,3% | 2,7% | 21,2% | 99,0% | 0,8% | 89% |
| **CNN (0,97)** | **95,2%** | **1,8%** | **10,7%** | **99,5%** | **0,4%** | **91%** |

Com a CNN, 89% dos campos são aceitos automaticamente com 99,5% de acerto, e
a revisão humana fica com os 11% restantes, onde está a maior parte dos erros.
A confiança do template quase não separa acerto de erro: ele só não erra porque
manda 93% dos campos para revisão.

**Sobre o limiar da CNN.** Na base de calibração, 0,95 já atingia a meta de
99,5% nos aceitos, mas na de teste ficou em 99,4%. O valor 0,97 atinge a meta
nas duas. Com ~1200 campos por base, poucos erros mudam essa conta; o limiar
definitivo deve sair da base real. Também testei aceitar só quando CNN e MLP
concordam (consenso): melhorou a base de calibração, mas não a de teste, então
ficou de fora.

## Estrutura

```
src/        módulos do pipeline, um por grupo de etapas
scripts/    geração de dados sintéticos, treino e testes
data/       brutas/ (fotos), mnist/ (fora do versionamento) e rotulos/
formulario/ formulário em branco para impressão (A4, PDF)
modelos/    classificadores treinados (fora do versionamento)
notebooks/  experimentos e comparações
saidas/     resultados gerados (fora do versionamento)
```

## Base de imagens

25 a 30 fotos do mesmo formulário, variando ângulo, distância, iluminação e caneta,
com rótulos em `data/rotulos/`. As fotos ficam fora do versionamento pelo `.gitignore`.
