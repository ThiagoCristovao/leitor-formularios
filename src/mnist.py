"""Leitura dos arquivos idx do MNIST (sem depender do PyTorch)."""

import gzip
from pathlib import Path

import numpy as np

PASTA_MNIST = Path(__file__).resolve().parents[1] / 'data' / 'mnist'


def disponivel(pasta=PASTA_MNIST):
    return (Path(pasta) / 't10k-images-idx3-ubyte.gz').exists()


def carregar_mnist(parte='train', pasta=PASTA_MNIST):
    """Le os arquivos idx do MNIST. Devolve (imagens uint8 Nx28x28, rotulos)."""
    prefixo = 'train' if parte == 'train' else 't10k'
    with gzip.open(Path(pasta) / f'{prefixo}-images-idx3-ubyte.gz') as f:
        imgs = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(Path(pasta) / f'{prefixo}-labels-idx1-ubyte.gz') as f:
        rot = np.frombuffer(f.read(), np.uint8, offset=8)
    return imgs, rot.astype(np.int64)
