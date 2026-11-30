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

Campos de letras (`saida.ALFABETOS`, a TURMA) usam uma CNN a parte, treinada
com o EMNIST Letters (26 classes, A-Z) pelo mesmo caminho de dados. A saida
dela e restrita ao alfabeto do campo. `carregar` devolve um `Leitor`, que
junta o classificador de digitos escolhido e a CNN de letras.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .mnist import PASTA_MNIST, carregar_emnist_letras, carregar_mnist  # noqa: F401
from .saida import DIGITOS, LAYOUT, LETRAS, alfabeto, associar_linhas
from .segmentacao import normalizar

PASTA_MODELOS = Path(__file__).resolve().parents[1] / 'modelos'


# ---------------------------------------------------------------- dados

def _mascara(img28, escala=2):
    """Amplia e binariza: aproxima a mascara de tinta que a etapa 6 recorta."""
    grande = cv2.resize(img28, None, fx=escala, fy=escala,
                        interpolation=cv2.INTER_LINEAR)
    return np.where(grande > 127, 255, 0).astype(np.uint8)


def com_perninha(mascara, rng):
    """Desenha no "1" o traco de entrada que a escrita brasileira usa.

    No MNIST (escrita americana), o "1" e quase sempre um traco reto. Aqui se
    escreve o "1" com um traco que desce do topo para a esquerda, e a rede
    treinada so com o MNIST o lia como "4" ou "7". O traco parte do ponto
    mais alto da tinta, desce para a esquerda num angulo de 25 a 60 graus e
    tem 30% a 60% da altura do digito, com a espessura do proprio traco.
    """
    ys, xs = np.nonzero(mascara)
    if len(ys) == 0:
        return mascara
    alt = ys.max() - ys.min() + 1
    topo = ys == ys.min()
    p = np.array([xs[topo].mean(), ys.min()])
    esp = max(1, int(round(2 * cv2.distanceTransform(mascara, cv2.DIST_L2, 3).max())))
    ang = np.radians(rng.uniform(25, 60))
    comp = rng.uniform(0.30, 0.60) * alt
    q = p + comp * np.array([-np.cos(ang), np.sin(ang)])
    m = mascara.copy()
    cv2.line(m, tuple(p.astype(int)), tuple(q.astype(int)), 255, esp)
    return m


def aumentar(mascara, rng, rotulo=None):
    """Variacoes de caligrafia e de segmentacao sobre uma mascara binaria.

    `rotulo=1` (digitos): metade dos "1" ganha o traco de entrada
    (`com_perninha`).
    """
    if rotulo == 1 and rng.random() < 0.5:
        mascara = com_perninha(mascara, rng)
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


def no_formato_do_pipeline(imgs, rng=None, rotulos=None):
    """Converte imagens 28x28 do MNIST para o formato da etapa 6.

    Com `rng`, aplica o aumento de dados; `rotulos` (so digitos) liga o
    aumento especifico do "1".
    """
    saida = np.empty((len(imgs), 28, 28), np.uint8)
    for i, img in enumerate(imgs):
        m = _mascara(img)
        if rng is not None:
            m = aumentar(m, rng, None if rotulos is None else int(rotulos[i]))
        saida[i] = normalizar(m)
    return saida


class _MNISTAumentado(torch.utils.data.Dataset):
    """Gera uma variacao nova de cada amostra a cada epoca."""

    def __init__(self, imgs, rotulos, semente=0, digitos=True):
        self.imgs, self.rotulos, self.semente = imgs, rotulos, semente
        self.digitos = digitos
        self.epoca = 0

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.semente, self.epoca, i))
        rot = self.rotulos[i:i + 1].numpy() if self.digitos else None
        x = no_formato_do_pipeline(self.imgs[i:i + 1], rng, rot)[0]
        return torch.from_numpy(x).float().div_(255).unsqueeze(0), self.rotulos[i]


def _iniciar_worker(_):
    cv2.setNumThreads(1)


# ---------------------------------------------------------------- redes

def _rede(arquitetura, n_classes=10):
    if arquitetura == 'mlp':
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, n_classes))
    return nn.Sequential(                                   # cnn
        nn.Conv2d(1, 32, 3), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 64, 3), nn.BatchNorm2d(64), nn.ReLU(),
        nn.MaxPool2d(2), nn.Dropout(0.25),
        nn.Flatten(),
        nn.Linear(64 * 12 * 12, 128), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(128, n_classes))


class Rede:
    """MLP ou CNN em PyTorch, com a interface comum `prever`.

    Com `classes=LETRAS`, a rede tem 26 saidas e e salva como
    `<arquitetura>_letras.pth`.
    """

    def __init__(self, arquitetura, classes=DIGITOS):
        self.classes = classes
        self.letras = classes == LETRAS
        self.nome = arquitetura.upper() + (' letras' if self.letras else '')
        self.arquitetura = arquitetura
        self.arquivo = arquitetura + ('_letras' if self.letras else '')
        self.modelo = _rede(arquitetura, len(classes))

    def treinar(self, imgs, rotulos, epocas=10, lote=128, lr=1e-3,
                workers=8, log=print):
        dados = _MNISTAumentado(imgs, torch.from_numpy(rotulos),
                                digitos=not self.letras)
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
    def prever(self, lote, permitidas=None):
        """Classe mais provavel de cada amostra (indice em `self.classes`).

        `permitidas`: subconjunto de `self.classes`; as demais sao excluidas
        e a confianca e renormalizada entre as que sobram.
        """
        self.modelo.eval()
        x = torch.from_numpy(np.asarray(lote, np.uint8)).float().div_(255)
        logitos = self.modelo(x.unsqueeze(1))
        if permitidas is not None and set(permitidas) != set(self.classes):
            fora = torch.tensor([c not in permitidas for c in self.classes])
            logitos[:, fora] = -torch.inf
        prob = torch.softmax(logitos, dim=1)
        conf, rot = prob.max(dim=1)
        return rot.numpy(), conf.numpy()

    def salvar(self, pasta=PASTA_MODELOS):
        Path(pasta).mkdir(exist_ok=True)
        torch.save(self.modelo.state_dict(), Path(pasta) / f'{self.arquivo}.pth')

    @classmethod
    def carregar(cls, arquitetura, pasta=PASTA_MODELOS, classes=DIGITOS):
        r = cls(arquitetura, classes)
        r.modelo.load_state_dict(torch.load(Path(pasta) / f'{r.arquivo}.pth',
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


class Leitor:
    """Classificador de digitos + CNN de letras, para os campos de letras.

    `nome` e `prever` sao os do classificador de digitos, de modo que os
    scripts que so avaliam digitos tratam o Leitor como antes.
    """

    def __init__(self, digitos, letras=None):
        self.digitos, self.letras = digitos, letras
        self.nome = digitos.nome

    def prever(self, lote):
        return self.digitos.prever(lote)


def carregar(nome, pasta=PASTA_MODELOS):
    """Carrega um classificador treinado: 'template', 'mlp' ou 'cnn'.

    Junta a CNN de letras se `modelos/cnn_letras.pth` existir.
    """
    digitos = Template.carregar(pasta) if nome == 'template' else Rede.carregar(nome, pasta)
    letras = (Rede.carregar('cnn', pasta, LETRAS)
              if (Path(pasta) / 'cnn_letras.pth').exists() else None)
    return Leitor(digitos, letras)


# ---------------------------------------------------------------- uso

def classificar(caracteres, classificador, alfabetos=None, layout=LAYOUT):
    """Preenche 'rotulo' e 'confianca' nas celulas nao vazias da etapa 6.

    As linhas sao associadas aos campos do layout; nas de um campo de letras
    (`saida.ALFABETOS`), o rotulo e a letra (str) lida pela CNN de letras,
    restrita ao alfabeto do campo. Nas demais, o digito (int).
    `alfabetos={}` le todos os campos como digitos (base sintetica).
    """
    letras = getattr(classificador, 'letras', None)
    campo_linha = associar_linhas([len(l) for l in caracteres], layout)
    alfa_linha = {k: alfabeto(nome, alfabetos)
                  for (nome, _), k in zip(layout, campo_linha) if k is not None}

    grupos = {}                         # alfabeto -> celulas cheias
    for k, linha in enumerate(caracteres):
        for c in linha:
            if c['vazia']:
                c['rotulo'], c['confianca'] = None, None
            else:
                grupos.setdefault(alfa_linha.get(k, DIGITOS), []).append(c)

    for alfa, cheias in grupos.items():
        lote = np.stack([c['normalizado'] for c in cheias])
        if set(alfa) <= set(DIGITOS):
            rot, conf = classificador.prever(lote)
            rot = [int(r) for r in rot]
        else:
            if letras is None:
                raise ValueError('campo de letras sem modelo: falta modelos/cnn_letras.pth '
                                 '(rode scripts/treinar_classificadores.py)')
            idx, conf = letras.prever(lote, permitidas=alfa)
            rot = [letras.classes[i] for i in idx]
        for c, r, p in zip(cheias, rot, conf):
            c['rotulo'], c['confianca'] = r, float(p)
    return caracteres
