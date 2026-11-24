"""Gera o formulario em branco para impressao (A4, PDF vetorial).

Uso:
    python scripts/gerar_formulario.py            # formulario/formulario_a4.pdf
    python scripts/gerar_formulario.py --png      # tambem uma previa em PNG

O desenho e o mesmo do formulario sintetico (`gerar_sintetico.folha_frontal`):
mesmos campos, mesma quantidade de caixas, mesmas proporcoes entre caixas,
espacamentos e linhas. Cada pixel do sintetico vira ESCALA mm. A escala nao e
a de 210 mm / 760 px porque, nela, as caixas da matricula ficariam a 4 mm da
borda direita, fora da area que muitas impressoras alcancam; com 0,27 mm/px
o conteudo fica centralizado, com ~14 mm de margem dos dois lados.

O pipeline nao depende do tamanho absoluto: a etapa 3 retifica a folha na
proporcao medida na foto, e os kernels da etapa 5 sao proporcionais a folha
e ao tamanho mediano das caixas.

Imprimir em tamanho real (100%, sem "ajustar a pagina"), em papel branco.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib.patches import Rectangle                           # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.gerar_sintetico import CAMPOS, CEL_H, CEL_W, PASSO, VALORES  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
A4 = (210.0, 297.0)                     # mm
ESCALA = 0.27                           # mm por pixel do formulario sintetico

# posicoes do sintetico, em px (ver folha_frontal)
TITULO_XY = (90, 90)                    # linha de base do titulo
ROTULO_X, CAIXA_X, Y0, PASSO_Y = 70, 330, 170, 110
DIREITA = CAIXA_X + (max(map(len, VALORES)) - 1) * PASSO + CEL_W
DESLOC_X = (A4[0] - (DIREITA - ROTULO_X) * ESCALA) / 2 - ROTULO_X * ESCALA

NOMES = {'MATRICULA': 'MATRÍCULA'}      # o Hershey do sintetico nao tem acento
TITULO = 'FORMULÁRIO DE CADASTRO'
INSTRUCOES = ('Escreva um algarismo por caixa, com caneta azul ou preta, '
              'começando pela primeira caixa.',
              'Procure não encostar o traço nas linhas das caixas.')

LINHA_PT = 2 * ESCALA / 25.4 * 72       # linha de 2 px do sintetico, em pontos


def mm(x_px, y_px):
    return DESLOC_X + x_px * ESCALA, y_px * ESCALA


def caixas_mm():
    """Caixas (x, y, w, h) em mm, na ordem de leitura, por campo."""
    caixas = {}
    for i, (campo, valor) in enumerate(zip(CAMPOS, VALORES)):
        y = Y0 + i * PASSO_Y
        caixas[campo] = [(*mm(CAIXA_X + j * PASSO, y), CEL_W * ESCALA, CEL_H * ESCALA)
                         for j in range(len(valor))]
    return caixas


def desenhar():
    fig = plt.figure(figsize=(A4[0] / 25.4, A4[1] / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, A4[0])
    ax.set_ylim(A4[1], 0)
    ax.set_axis_off()

    ax.text(*mm(*TITULO_XY), TITULO, fontsize=21, fontweight='bold',
            va='baseline', ha='left')
    for i, (campo, caixas) in enumerate(caixas_mm().items()):
        y = Y0 + i * PASSO_Y
        ax.text(*mm(ROTULO_X, y + 42), NOMES.get(campo, campo), fontsize=14,
                fontweight='bold', va='baseline', ha='left')
        for x, y_mm, w, h in caixas:
            ax.add_patch(Rectangle((x, y_mm), w, h, fill=False, lw=LINHA_PT,
                                   ec='black', joinstyle='miter'))

    y_inst = Y0 + len(CAMPOS) * PASSO_Y + 30
    for k, linha in enumerate(INSTRUCOES):
        ax.text(*mm(ROTULO_X, y_inst + 22 * k), linha, fontsize=9,
                color='#333333', va='baseline', ha='left')
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--saida', default=str(RAIZ / 'formulario' / 'formulario_a4.pdf'))
    ap.add_argument('--png', action='store_true', help='grava tambem uma previa PNG')
    ap.add_argument('--dpi', type=int, default=150, help='resolucao da previa')
    args = ap.parse_args()

    plt.rcParams['pdf.fonttype'] = 42           # fonte TrueType embutida
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    fig = desenhar()
    fig.savefig(saida)
    print(f'gravado {saida}')
    if args.png:
        png = saida.with_suffix('.png')
        fig.savefig(png, dpi=args.dpi)
        print(f'gravado {png}')
    x, y, w, h = caixas_mm()['MATRICULA'][-1]
    print(f'caixa {w:.1f} x {h:.1f} mm; margem direita {A4[0] - x - w:.1f} mm')


if __name__ == '__main__':
    main()
