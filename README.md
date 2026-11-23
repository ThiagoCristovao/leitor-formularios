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
| 7 | Classificação (CNN, MLP, template matching) | pendente |
| 8 | Saída estruturada e métricas | pendente |

## Instalação

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

Validação das etapas 1 a 6 sobre um formulário sintético, gerado com perspectiva,
gradiente de iluminação e ruído:

```bash
python scripts/gerar_sintetico.py
python scripts/testar_etapas.py        # semente 0, grava as imagens em saidas/
python scripts/testar_etapas.py 100    # resumo sobre 100 perspectivas/ruídos
```

O gerador tem dois modos. No **impresso**, cada caixa recebe um dígito numa
fonte fixa. No **manuscrito simulado**, cada dígito varia em fonte, tamanho,
espessura, inclinação, posição dentro da caixa (às vezes encostado na linha) e
cor da caneta, tem traços partidos, e 15% das caixas ficam em branco. O gerador
devolve também a caixa de cada dígito, o que permite medir a segmentação.

As imagens de cada etapa vão para `saidas/` (`etapa2_deteccao.png` a
`etapa6_caracteres.png`, e as mesmas com prefixo `manuscrito_`).

### Resultados atuais (100 sementes por cenário)

| Cenário | Grade completa | Vazia/preenchida correta | Caracteres com IoU ≥ 0,7 |
|---|---|---|---|
| Impresso | 100/100 | 1200/1200 | 1200/1200 |
| Manuscrito simulado | 100/100 | 1200/1200 | 1031/1033 |
| Impresso, 25 falhas nas linhas | 82/100 | 1181/1181 | 1180/1200 |
| Manuscrito, 25 falhas nas linhas | 81/100 | 1177/1177 | 999/1033 |

- **Etapas 2–3:** erro médio de 1,7 px na localização dos vértices da folha.
- **Etapa 5:** erro médio de 0,9 px no centro das células. O IoU de ~0,85 com
  o gabarito reflete só a comparação do *interior* detectado com o retângulo
  traçado pelo centro da linha.
- **Etapa 6:** IoU médio de 0,94 (impresso) e 0,92 (manuscrito) entre a caixa
  do caractere segmentado e a do dígito verdadeiro.
- **Linhas com falhas** são um teste de estresse: 25 quadrados de 4×4 px apagados
  sobre as linhas, cerca de dois por célula. Quando várias falhas caem no mesmo
  lado, a célula se perde. Nas células encontradas, a etapa 6 continua sem erros
  de vazia/preenchida.

A etapa 5 leva ~13 ms e a etapa 6 ~2 ms por folha. Em 200 sementes, o manuscrito
simulado mantém grade completa em 200/200 e vazia/preenchida correta em 2400/2400.

Sobre uma imagem real:

```python
import cv2
from src import pipeline

r = pipeline.processar(cv2.imread('data/brutas/foto01.jpg'), metodo_bin='gauss')
cv2.imwrite('saidas/retificada.png', r['retificada'])

# r['caracteres'] tem uma lista por linha do formulario (um campo por linha);
# cada celula traz 'vazia', 'caixa' (na folha retificada) e 'normalizado' (28x28)
for i, linha in enumerate(r['caracteres']):
    entradas = [c['normalizado'] for c in linha if not c['vazia']]  # etapa 7
```

## Etapa 5 — localização da grade

Implementada em `src/grade.py`, sobre a binária da folha retificada. Uma faixa
de 1% junto à borda é zerada antes, porque a homografia deixa ali resíduos do
fundo.

1. **Realce das linhas por morfologia.** Abertura com elemento estruturante
   retangular horizontal (`larg/20` ≈ 40 px) e vertical (`alt/24` ≈ 44 px).
   Só sobrevivem traços mais longos que o kernel, isto é, as linhas da tabela.
   Texto impresso, dígitos e ruído somem. O kernel fica perto de 70% do lado
   de uma célula, o maior comprimento que ainda preserva as linhas, para que
   traços longos de dígitos manuscritos também sejam removidos.
2. **Grade por `HoughLinesP`.** A abertura longa perde as linhas interrompidas,
   porque cada pedaço fica menor que o kernel. Por isso o Hough roda sobre uma
   abertura **curta** (1/3 do kernel), que preserva os fragmentos. Ele exige o
   comprimento do kernel longo e emenda lacunas de até 16 px. Assim, fragmentos
   colineares viram uma linha e traços de dígito, curtos, ficam de fora. Os
   segmentos aceitos precisam estar a até 10° da horizontal ou da vertical e ter
   **ao menos uma ponta encostada numa linha perpendicular**, já que linhas da
   tabela terminam em cantos. Esse filtro elimina o segmento falso formado por
   dois dígitos encostados na mesma linha vertical, um de cada lado. A grade
   final é a união dos segmentos redesenhados com a máscara da abertura longa,
   seguida de um fechamento 5×5 que sela frestas nos cantos. O fechamento é
   seguro aqui porque a grade já não contém dígitos.
3. **Células por `findContours` com `RETR_TREE`.** As células são os contornos
   *com pai* na hierarquia (os buracos dentro das caixas), filtrados por área,
   proporção e retangularidade. Isso descarta os vãos estreitos entre caixas
   vizinhas e o interior da moldura. Depois são agrupadas em linhas pelo centro
   vertical e ordenadas da esquerda para a direita.

**Por que dois caminhos.** A primeira versão fazia um fechamento direcional
*antes* da abertura, para emendar falhas nas linhas. No sintético impresso
funcionava, mas com o manuscrito simulado a grade completa caiu para 0/30: o
fechamento também emendava os traços dos dígitos em blocos longos o bastante
para sobreviver à abertura. Separar os dois papéis resolveu o problema. A
abertura longa, sem fechamento, fica imune aos dígitos. O Hough sobre a abertura
curta reconstrói as linhas partidas.

Limitação conhecida: um traço manuscrito mais longo que o kernel sobrevive à
abertura. Se ele fica solto dentro da célula, não atrapalha: vira filho do buraco
na hierarquia e a caixa da célula não muda. Mas se encosta nas bordas de cima e
de baixo (um "1" que atravessa a caixa), divide a célula em duas, e as duas
passam nos filtros. Em teste sintético, a célula de TURMA virou duas caixas de 35
e 17 px de largura. Uma correção possível, a avaliar com a base real, é rejeitar
ou fundir caixas muito mais estreitas que a mediana da linha.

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
É o caso dos 2 caracteres manuscritos abaixo de IoU 0,7 na tabela acima (0,62
e 0,69), sempre com a maior parte do dígito preservada.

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
