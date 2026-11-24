"""Etapa 7 - classificacao dos digitos.

Tres classificadores com a mesma interface, para comparacao:

- `Template`: casamento de modelos (cv2.matchTemplate, TM_CCOEFF_NORMED).
  Os modelos de cada classe sao os centroides de um k-means (cv2.kmeans)
  sobre as amostras de treino; a entrada e comparada com todos, com
  tolerancia de +-2 px de deslocamento.
- `MLP`: rede totalmente conectada 784-256-128-10.
- `CNN`: duas convolucoes 3x3 + max pooling + duas camadas densas.

Treino com o MNIST. As amostras passam pelo mesmo caminho que um caractere
segmentado na etapa 6 (mascara binaria -> `segmentacao.normalizar`), para que
treino e uso vejam a mesma distribuicao; o aumento de dados imita escrita a
mao fotografada (inclinacao, cisalhamento, espessura, tracos partidos).

Todos recebem um lote uint8 (N, 28, 28) e devolvem (rotulos, confianca).
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .mnist import PASTA_MNIST, carregar_mnist                    # noqa: F401
from .segmentacao import normalizar

PASTA_MODELOS = Path(__file__).resolve().parents[1] / 'modelos'


# ---------------------------------------------------------------- dados

def _mascara(img28, escala=2):
    """Amplia e binariza: aproxima a mascara de tinta que a etapa 6 recorta."""
    grande = cv2.resize(img28, None, fx=escala, fy=escala,
                        interpolation=cv2.INTER_LINEAR)
    return np.where(grande > 127, 255, 0).astype(np.uint8)


def aumentar(mascara, rng):
    """Variacoes de caligrafia e de segmentacao sobre uma mascara binaria."""
    h, w = mascara.shape
    m = cv2.copyMakeBorder(mascara, h // 2, h // 2, w // 2, w // 2,
                           cv2.BORDER_CONSTANT, value=0)
    c = np.array(m.shape[::-1], float) / 2

    A = cv2.getRotationMatrix2D(tuple(c), rng.uniform(-12, 12), 1.0)[:, :2]
    A = A @ np.array([[1, rng.uniform(-0.3, 0.3)], [0, 1]])
    A = A @ np.diag([rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2)])
    M = np.hstack([A, (c - A @ c)[:, None]])
    m = cv2.warpAffine(m, M, m.shape[::-1], flags=cv2.INTER_NEAREST)

    r = rng.random()
    if r < 0.2:
        m = cv2.erode(m, np.ones((2, 2), np.uint8))
    elif r < 0.45:
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))

    if rng.random() < 0.3:                          # tracos partidos
        ys, xs = np.nonzero(m)
        for _ in range(int(rng.integers(1, 3))):
            if len(ys) == 0:
                break
            i = rng.integers(len(ys))
            ang = rng.uniform(0, np.pi)
            v = 30 * np.array([np.cos(ang), np.sin(ang)])
            p = np.array([xs[i], ys[i]])
            cv2.line(m, tuple((p - v).astype(int)), tuple((p + v).astype(int)),
                     0, int(rng.integers(1, 3)))
    return m if cv2.countNonZero(m) else mascara


def no_formato_do_pipeline(imgs, rng=None):
    """Converte imagens 28x28 do MNIST para o formato da etapa 6."""
    saida = np.empty((len(imgs), 28, 28), np.uint8)
    for i, img in enumerate(imgs):
        m = _mascara(img)
        if rng is not None:
            m = aumentar(m, rng)
        saida[i] = normalizar(m)
    return saida


class _MNISTAumentado(torch.utils.data.Dataset):
    """Gera uma variacao nova de cada amostra a cada epoca."""

    def __init__(self, imgs, rotulos, semente=0):
        self.imgs, self.rotulos, self.semente = imgs, rotulos, semente
        self.epoca = 0

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.semente, self.epoca, i))
        x = no_formato_do_pipeline(self.imgs[i:i + 1], rng)[0]
        return torch.from_numpy(x).float().div_(255).unsqueeze(0), self.rotulos[i]


def _iniciar_worker(_):
    cv2.setNumThreads(1)


# ---------------------------------------------------------------- redes

def _rede(arquitetura):
    if arquitetura == 'mlp':
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 10))
    return nn.Sequential(                                   # cnn
        nn.Conv2d(1, 32, 3), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 64, 3), nn.BatchNorm2d(64), nn.ReLU(),
        nn.MaxPool2d(2), nn.Dropout(0.25),
        nn.Flatten(),
        nn.Linear(64 * 12 * 12, 128), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(128, 10))


class Rede:
    """MLP ou CNN em PyTorch, com a interface comum `prever`."""

    def __init__(self, arquitetura):
        self.nome = arquitetura.upper()
        self.arquitetura = arquitetura
        self.modelo = _rede(arquitetura)

    def treinar(self, imgs, rotulos, epocas=10, lote=128, lr=1e-3,
                workers=8, log=print):
        dados = _MNISTAumentado(imgs, torch.from_numpy(rotulos))
        carregador = torch.utils.data.DataLoader(
            dados, batch_size=lote, shuffle=True, num_workers=workers,
            worker_init_fn=_iniciar_worker, persistent_workers=False)
        otim = torch.optim.Adam(self.modelo.parameters(), lr=lr)
        agenda = torch.optim.lr_scheduler.OneCycleLR(
            otim, max_lr=lr * 3, total_steps=epocas * len(carregador))
        perda_fn = nn.CrossEntropyLoss()
        for ep in range(epocas):
            dados.epoca = ep
            self.modelo.train()
            soma, acertos, n = 0.0, 0, 0
            for x, y in carregador:
                otim.zero_grad()
                saida = self.modelo(x)
                perda = perda_fn(saida, y)
                perda.backward()
                otim.step()
                agenda.step()
                soma += perda.item() * len(y)
                acertos += (saida.argmax(1) == y).sum().item()
                n += len(y)
            log(f'  {self.nome} epoca {ep + 1}/{epocas}: perda {soma / n:.4f}, '
                f'acuracia de treino {acertos / n:.4f}')
        return self

    @torch.no_grad()
    def prever(self, lote):
        self.modelo.eval()
        x = torch.from_numpy(np.asarray(lote, np.uint8)).float().div_(255)
        prob = torch.softmax(self.modelo(x.unsqueeze(1)), dim=1)
        conf, rot = prob.max(dim=1)
        return rot.numpy(), conf.numpy()

    def salvar(self, pasta=PASTA_MODELOS):
        Path(pasta).mkdir(exist_ok=True)
        torch.save(self.modelo.state_dict(), Path(pasta) / f'{self.arquitetura}.pth')

    @classmethod
    def carregar(cls, arquitetura, pasta=PASTA_MODELOS):
        r = cls(arquitetura)
        r.modelo.load_state_dict(torch.load(Path(pasta) / f'{arquitetura}.pth',
                                            weights_only=True))
        r.modelo.eval()
        return r


# ---------------------------------------------------------------- template

class Template:
    """Casamento de modelos com k modelos por classe."""

    nome = 'Template'

    def __init__(self, k=10, folga=2):
        self.k, self.folga = k, folga
        self.modelos = None             # (10 * k, 28, 28) float32
        self.classes = None             # (10 * k,)

    def treinar(self, imgs, rotulos, log=print):
        """k-means por classe sobre amostras ja no formato do pipeline."""
        modelos, classes = [], []
        criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
        for c in range(10):
            x = imgs[rotulos == c].reshape(-1, 784).astype(np.float32)
            _, _, centros = cv2.kmeans(x, self.k, None, criterio, 3,
                                       cv2.KMEANS_PP_CENTERS)
            modelos.append(centros.reshape(-1, 28, 28))
            classes += [c] * self.k
        self.modelos = np.concatenate(modelos).astype(np.float32)
        self.classes = np.array(classes)
        log(f'  Template: {len(self.modelos)} modelos ({self.k} por classe)')
        return self

    def prever(self, lote):
        f = self.folga
        rot = np.empty(len(lote), np.int64)
        conf = np.empty(len(lote), np.float32)
        for i, img in enumerate(lote):
            busca = cv2.copyMakeBorder(img.astype(np.float32), f, f, f, f,
                                       cv2.BORDER_CONSTANT, value=0)
            notas = [cv2.matchTemplate(busca, m, cv2.TM_CCOEFF_NORMED).max()
                     for m in self.modelos]
            j = int(np.argmax(notas))
            rot[i], conf[i] = self.classes[j], notas[j]
        return rot, conf

    def salvar(self, pasta=PASTA_MODELOS):
        Path(pasta).mkdir(exist_ok=True)
        np.savez_compressed(Path(pasta) / 'template.npz', modelos=self.modelos,
                            classes=self.classes, k=self.k, folga=self.folga)

    @classmethod
    def carregar(cls, pasta=PASTA_MODELOS):
        d = np.load(Path(pasta) / 'template.npz')
        t = cls(int(d['k']), int(d['folga']))
        t.modelos, t.classes = d['modelos'], d['classes']
        return t


def carregar(nome, pasta=PASTA_MODELOS):
    """Carrega um classificador treinado: 'template', 'mlp' ou 'cnn'."""
    return Template.carregar(pasta) if nome == 'template' else Rede.carregar(nome, pasta)


# ---------------------------------------------------------------- uso

def classificar(caracteres, classificador):
    """Preenche 'rotulo' e 'confianca' nas celulas nao vazias da etapa 6."""
    cheias = [c for linha in caracteres for c in linha if not c['vazia']]
    if cheias:
        rot, conf = classificador.prever(np.stack([c['normalizado'] for c in cheias]))
        for c, r, p in zip(cheias, rot, conf):
            c['rotulo'], c['confianca'] = int(r), float(p)
    for linha in caracteres:
        for c in linha:
            if c['vazia']:
                c['rotulo'], c['confianca'] = None, None
    return caracteres
