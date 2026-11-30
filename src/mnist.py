"""Leitura dos arquivos idx do MNIST e do EMNIST Letters (sem PyTorch)."""

import gzip
from pathlib import Path

import numpy as np

PASTA_MNIST = Path(__file__).resolve().parents[1] / 'data' / 'mnist'
PASTA_EMNIST = Path(__file__).resolve().parents[1] / 'data' / 'emnist'


def disponivel(pasta=PASTA_MNIST):
    return (Path(pasta) / 't10k-images-idx3-ubyte.gz').exists()


def _ler_idx(imagens, rotulos):
    with gzip.open(imagens) as f:
        imgs = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(rotulos) as f:
        rot = np.frombuffer(f.read(), np.uint8, offset=8)
    return imgs, rot.astype(np.int64)


def carregar_mnist(parte='train', pasta=PASTA_MNIST):
    """Le os arquivos idx do MNIST. Devolve (imagens uint8 Nx28x28, rotulos)."""
    prefixo = 'train' if parte == 'train' else 't10k'
    return _ler_idx(Path(pasta) / f'{prefixo}-images-idx3-ubyte.gz',
                    Path(pasta) / f'{prefixo}-labels-idx1-ubyte.gz')


def carregar_emnist_letras(parte='train', pasta=PASTA_EMNIST):
    """Le o EMNIST Letters: (imagens uint8 Nx28x28, rotulos 0-25 = A-Z).

    Maiusculas e minusculas da mesma letra formam uma classe so. As imagens
    do EMNIST vem transpostas em relacao ao MNIST; aqui ja saem na
    orientacao de leitura.
    """
    prefixo = Path(pasta) / f'emnist-letters-{"train" if parte == "train" else "test"}'
    imgs, rot = _ler_idx(f'{prefixo}-images-idx3-ubyte.gz',
                         f'{prefixo}-labels-idx1-ubyte.gz')
    return np.ascontiguousarray(imgs.transpose(0, 2, 1)), rot - 1
