"""Avalia a etapa 7 de ponta a ponta nos formularios sinteticos.

Uso:  python scripts/avaliar_classificacao.py [n_sementes]

Requer os modelos de scripts/treinar_classificadores.py. Para cada semente,
roda o pipeline completo (etapas 1 a 7) e compara cada digito lido com o
gabarito, em tres cenarios:

- impresso: os digitos fixos de VALORES, em fonte impressa;
- manuscrito: digitos sorteados de 0 a 9, cada um uma amostra real de
  escrita a mao do conjunto de *teste* do MNIST (nao visto no treino),
  colada na caixa e fotografada junto com a folha;
- fontes: caligrafia simulada com fontes Hershey (o modo usado para
  estressar as etapas 5 e 6). Varias fontes tem convencoes tipograficas
  raras na escrita a mao ("1" com pe, "0" cortado), entao este cenario
  mede outra coisa e e so informativo.

Imprime a acuracia por digito e por campo (todos os digitos do campo
certos) e grava em saidas/ as matrizes de confusao e os erros da CNN.
"""

import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                    # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.gerar_sintetico import CAMPOS, folha_frontal, fotografar   # noqa: E402
from scripts.testar_etapas import associar, projetar               # noqa: E402
from src import classificacao, pipeline                            # noqa: E402

NOMES = ('template', 'mlp', 'cnn')


CENARIOS = (('impresso', False, None), ('manuscrito', True, 'mnist'),
             ('fontes', True, None))


def coletar(n, manuscrito, mnist=None):
    """Roda as etapas 1-6 e junta, por digito, a entrada 28x28 e o gabarito.

    Devolve (amostras, campos): `amostras` sao (rotulo verdadeiro, imagem
    28x28 ou None se a etapa 5/6 perdeu o digito); `campos` agrupa os indices
    das amostras de cada campo de cada folha.
    """
    amostras, campos = [], []
    for s in range(n):
        frontal, celulas, digitos = folha_frontal(manuscrito, s,
                                                  aleatorio=manuscrito,
                                                  mnist=mnist)
        foto, cantos = fotografar(frontal, s)
        r = pipeline.processar(foto)
        if r['vertices'] is None:
            continue
        det = [c for linha in r['celulas'] for c in linha]
        segs = [c for linha in r['caracteres'] for c in linha]
        pares = associar(det, projetar(celulas, cantos, r['H']))

        # celulas do gabarito agrupadas por campo (mesma linha, mesmo y)
        ys = sorted({y for _, y, _, _ in celulas})
        for y_campo in ys:
            idx = []
            for k, (cel, (d, _)) in enumerate(zip(celulas, digitos)):
                if cel[1] != y_campo or d is None:
                    continue
                seg = segs[pares[k]] if pares[k] is not None else None
                img = seg['normalizado'] if seg and not seg['vazia'] else None
                idx.append(len(amostras))
                amostras.append((int(d), img))
            campos.append(idx)
    return amostras, campos


def avaliar(clf, amostras, campos):
    validas = [i for i, (_, img) in enumerate(amostras) if img is not None]
    pred = np.full(len(amostras), -1)
    conf = np.zeros(len(amostras))
    if validas:
        rot, p = clf.prever(np.stack([amostras[i][1] for i in validas]))
        pred[validas], conf[validas] = rot, p
    verd = np.array([d for d, _ in amostras])
    campos_ok = sum(all(pred[i] == verd[i] for i in c) for c in campos)
    return {'pred': pred, 'conf': conf, 'verd': verd,
            'acc': np.mean(pred == verd), 'perdidos': len(amostras) - len(validas),
            'campos_ok': campos_ok, 'n_campos': len(campos)}


def matriz_confusao(res, titulo, eixo):
    m = np.zeros((10, 10), int)
    for v, p in zip(res['verd'], res['pred']):
        if p >= 0:
            m[v, p] += 1
    eixo.imshow(m, cmap='Blues')
    for i in range(10):
        for j in range(10):
            if m[i, j]:
                eixo.text(j, i, m[i, j], ha='center', va='center', fontsize=7,
                          color='white' if m[i, j] > m.max() / 2 else 'black')
    eixo.set_xticks(range(10))
    eixo.set_yticks(range(10))
    eixo.set_xlabel('previsto')
    eixo.set_ylabel('verdadeiro')
    eixo.set_title(titulo, fontsize=10)


def mosaico_erros(amostras, res, caminho, maximo=40):
    erros = [i for i in range(len(amostras))
             if res['pred'][i] >= 0 and res['pred'][i] != res['verd'][i]][:maximo]
    if not erros:
        return 0
    tiles = []
    for i in erros:
        t = cv2.resize(amostras[i][1], None, fx=3, fy=3,
                       interpolation=cv2.INTER_NEAREST)
        t = cv2.cvtColor(np.pad(t, ((0, 16), (0, 0))), cv2.COLOR_GRAY2BGR)
        cv2.putText(t, f"{res['verd'][i]}->{res['pred'][i]}", (4, 96),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
        tiles.append(np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=128))
    while len(tiles) % 10:
        tiles.append(np.full_like(tiles[0], 128))
    linhas = [np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]
    cv2.imwrite(caminho, np.vstack(linhas))
    return len(erros)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    Path('saidas').mkdir(exist_ok=True)
    clfs = {nome: classificacao.carregar(nome) for nome in NOMES}

    mnist_teste = classificacao.carregar_mnist('test')

    fig, eixos = plt.subplots(3, 3, figsize=(13, 12.5))
    for linha, (rotulo, manuscrito, fonte) in enumerate(CENARIOS):
        amostras, campos = coletar(n, manuscrito,
                                   mnist_teste if fonte == 'mnist' else None)
        classes = sorted({d for d, _ in amostras})
        print(f'\n== {rotulo}: {n} folhas, {len(amostras)} digitos '
              f'(classes {"".join(map(str, classes))}), {len(campos)} campos '
              f'({", ".join(CAMPOS)}) ==')
        print(f'{"classificador":14s} {"acuracia/digito":>16s} {"campos certos":>15s}'
              f' {"conf. media acerto/erro":>25s}')
        for col, (nome, clf) in enumerate(clfs.items()):
            res = avaliar(clf, amostras, campos)
            ok = res['pred'] == res['verd']
            errou = (~ok) & (res['pred'] >= 0)
            conf_ok = res['conf'][ok].mean() if ok.any() else float('nan')
            conf_err = res['conf'][errou].mean() if errou.any() else float('nan')
            print(f'{clf.nome:14s} {res["acc"]:16.4f} '
                  f'{res["campos_ok"]:7d}/{res["n_campos"]:<7d} '
                  f'{conf_ok:12.3f} / {conf_err:.3f}')
            matriz_confusao(res, f'{clf.nome} - {rotulo} ({res["acc"]:.1%})',
                            eixos[linha, col])
            if nome == 'cnn':
                k = mosaico_erros(amostras, res,
                                  f'saidas/etapa7_erros_cnn_{rotulo}.png')
                print(f'  (digitos perdidos nas etapas 5-6: {res["perdidos"]}; '
                      f'{k} erros da CNN em saidas/etapa7_erros_cnn_{rotulo}.png)')
    fig.tight_layout()
    fig.savefig('saidas/etapa7_confusao.png', dpi=110)
    print('\nmatrizes de confusao em saidas/etapa7_confusao.png')


if __name__ == '__main__':
    main()
