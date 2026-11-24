"""Treina os tres classificadores da etapa 7 com o MNIST e salva em modelos/.

Uso:  python scripts/treinar_classificadores.py [epocas]

Os arquivos do MNIST devem estar em data/mnist/ (ver README). Ao final,
avalia cada classificador no conjunto de teste do MNIST, convertido para o
formato da etapa 6, limpo e com o mesmo aumento de dados do treino.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classificacao as C                                 # noqa: E402


def avaliar(clf, x, y):
    t = time.time()
    rot, _ = clf.prever(x)
    return (rot == y).mean(), (time.time() - t) / len(x) * 1e3


def main():
    epocas = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    torch.manual_seed(0)
    torch.set_num_threads(8)

    x, y = C.carregar_mnist('train')
    xt, yt = C.carregar_mnist('test')
    print(f'MNIST: {len(x)} treino, {len(xt)} teste')

    teste_limpo = C.no_formato_do_pipeline(xt)
    teste_aum = C.no_formato_do_pipeline(xt, np.random.default_rng(123))

    resultados = []

    t = time.time()
    rng = np.random.default_rng(0)
    base = np.concatenate([C.no_formato_do_pipeline(x),
                           C.no_formato_do_pipeline(x, rng)])
    template = C.Template().treinar(base, np.concatenate([y, y]))
    template.salvar()
    resultados.append((template, time.time() - t))

    for arq in ('mlp', 'cnn'):
        print(f'treinando {arq.upper()} ({epocas} epocas)...')
        t = time.time()
        rede = C.Rede(arq).treinar(x, y, epocas=epocas)
        rede.salvar()
        resultados.append((rede, time.time() - t))

    print(f'\n{"classificador":14s} {"treino":>8s} {"MNIST teste":>12s} '
          f'{"com aumento":>12s} {"ms/digito":>10s}')
    for clf, t_treino in resultados:
        ac_l, ms = avaliar(clf, teste_limpo, yt)
        ac_a, _ = avaliar(clf, teste_aum, yt)
        print(f'{clf.nome:14s} {t_treino:7.0f}s {ac_l:12.4f} {ac_a:12.4f} {ms:10.3f}')
    print(f'\nmodelos salvos em {C.PASTA_MODELOS}')


if __name__ == '__main__':
    main()
