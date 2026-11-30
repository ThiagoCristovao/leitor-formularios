"""Treina os classificadores da etapa 7 e salva em modelos/.

Uso:  python scripts/treinar_classificadores.py [epocas] [--so-letras | --so-digitos]

Digitos: template, MLP e CNN com o MNIST (data/mnist/). Letras (campo TURMA):
uma CNN com o EMNIST Letters (data/emnist/), se os arquivos existirem; ver
README. --so-letras pula os digitos; --so-digitos pula as letras. Ao final, avalia cada classificador no
conjunto de teste, convertido para o formato da etapa 6, limpo e com o mesmo
aumento de dados do treino.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classificacao as C                                 # noqa: E402
from src.mnist import PASTA_EMNIST                                 # noqa: E402


def avaliar(clf, x, y):
    t = time.time()
    rot, _ = clf.prever(x)
    return (rot == y).mean(), (time.time() - t) / len(x) * 1e3


def treinar_digitos(epocas):
    x, y = C.carregar_mnist('train')
    xt, yt = C.carregar_mnist('test')
    print(f'MNIST: {len(x)} treino, {len(xt)} teste')

    modelos = []
    t = time.time()
    rng = np.random.default_rng(0)
    base = np.concatenate([C.no_formato_do_pipeline(x),
                           C.no_formato_do_pipeline(x, rng, y)])
    template = C.Template().treinar(base, np.concatenate([y, y]))
    template.salvar()
    modelos.append((template, time.time() - t))

    for arq in ('mlp', 'cnn'):
        print(f'treinando {arq.upper()} ({epocas} epocas)...')
        t = time.time()
        rede = C.Rede(arq).treinar(x, y, epocas=epocas)
        rede.salvar()
        modelos.append((rede, time.time() - t))
    return [(clf, t, xt, yt) for clf, t in modelos]


def treinar_letras(epocas):
    x, y = C.carregar_emnist_letras('train')
    xt, yt = C.carregar_emnist_letras('test')
    print(f'EMNIST Letters: {len(x)} treino, {len(xt)} teste')
    print(f'treinando CNN de letras ({epocas} epocas)...')
    t = time.time()
    rede = C.Rede('cnn', C.LETRAS).treinar(x, y, epocas=epocas)
    rede.salvar()
    return [(rede, time.time() - t, xt, yt)]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    epocas = int(args[0]) if args else 10
    torch.manual_seed(0)
    torch.set_num_threads(8)

    resultados = []
    if '--so-letras' not in sys.argv:
        resultados += treinar_digitos(epocas)
    if '--so-digitos' in sys.argv:
        pass
    elif (PASTA_EMNIST / 'emnist-letters-train-images-idx3-ubyte.gz').exists():
        resultados += treinar_letras(epocas)
    else:
        print(f'EMNIST Letters ausente em {PASTA_EMNIST}: CNN de letras nao treinada')

    print(f'\n{"classificador":14s} {"treino":>8s} {"teste":>12s} '
          f'{"com aumento":>12s} {"ms/amostra":>10s}')
    for clf, t_treino, xt, yt in resultados:
        ac_l, ms = avaliar(clf, C.no_formato_do_pipeline(xt), yt)
        ac_a, _ = avaliar(clf, C.no_formato_do_pipeline(xt, np.random.default_rng(123)), yt)
        print(f'{clf.nome:14s} {t_treino:7.0f}s {ac_l:12.4f} {ac_a:12.4f} {ms:10.3f}')
    print(f'\nmodelos salvos em {C.PASTA_MODELOS}')


if __name__ == '__main__':
    main()
