"""Encadeia as etapas implementadas ate aqui (1 a 7)."""

import cv2
import numpy as np

from . import binarizacao, folha, grade, preprocessamento, segmentacao
from .saida import LAYOUT, associar_linhas

# rotacao do cv2 -> giro em graus (sentido horario)
_ROTACOES = {None: 0, cv2.ROTATE_90_CLOCKWISE: 90, cv2.ROTATE_180: 180,
             cv2.ROTATE_90_COUNTERCLOCKWISE: 270}


def _matriz_rotacao(codigo, larg, alt):
    """Homografia 3x3 equivalente a cv2.rotate numa imagem larg x alt."""
    graus = _ROTACOES[codigo]
    if graus == 90:
        return np.array([[0, -1, alt - 1], [1, 0, 0], [0, 0, 1]], np.float64)
    if graus == 180:
        return np.array([[-1, 0, larg - 1], [0, -1, alt - 1], [0, 0, 1]], np.float64)
    if graus == 270:
        return np.array([[0, 1, 0], [-1, 0, larg - 1], [0, 0, 1]], np.float64)
    return np.eye(3)


def _nota_layout(celulas, layout=LAYOUT):
    """Quantos campos do layout casam, com o numero certo de caixas."""
    n = [len(l) for l in celulas]
    return sum(k is not None and n[k] == esp
               for (_, esp), k in zip(layout, associar_linhas(n, layout)))


def _orientar(reta, metodo_bin):
    """Gira a folha retificada ate a grade casar com o layout.

    A homografia nao sabe qual lado e o topo. Folha deitada (mais larga que
    alta) testa 90 e 270 graus; em pe, 0 e, se a grade nao casar inteira,
    180. Fica a rotacao com mais campos casados (empate: a primeira).
    """
    alt, larg = reta.shape[:2]
    codigos = ((cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE)
               if larg > alt else (None, cv2.ROTATE_180))
    melhor = None
    for cod in codigos:
        img = reta if cod is None else cv2.rotate(reta, cod)
        binaria = binarizacao.METODOS[metodo_bin](preprocessamento.cinza(img))
        g = grade.localizar(binaria)
        nota = _nota_layout(g['celulas'])
        if melhor is None or nota > melhor[0]:
            melhor = (nota, cod, img, binaria, g)
        if nota == len(LAYOUT):
            break
    _, cod, img, binaria, g = melhor
    return img, binaria, g, _matriz_rotacao(cod, larg, alt)


def processar(img_bgr, metodo_bin='gauss', classificador=None, alfabetos=None):
    """Devolve um dicionario com o resultado de cada etapa.

    Etapa 2: Canny e contornos (`folha.detectar_folha`); se nao achar um
    quadrilatero, segmentacao por brilho (`folha.detectar_folha_brilho`).
    'deteccao' diz qual das duas achou a folha. A folha retificada e girada
    ate a grade casar com o layout; 'H' ja inclui esse giro.

    A etapa 7 so roda se `classificador` for dado (ver
    `classificacao.carregar`); ela preenche 'rotulo' e 'confianca' em cada
    celula de 'caracteres'. `alfabetos`: ver `classificacao.classificar`.
    """
    prep = preprocessamento.preparar(img_bgr)
    vertices, deteccao = folha.detectar_folha(prep), 'canny'
    if vertices is None:
        vertices = folha.detectar_folha_brilho(preprocessamento.cinza(img_bgr))
        deteccao = 'brilho'
    if vertices is None:
        return {'prep': prep, 'vertices': None}

    reta, H = folha.retificar(img_bgr, vertices)
    reta, binaria, g, R = _orientar(reta, metodo_bin)
    caracteres = segmentacao.segmentar(binaria, g['celulas'])
    if classificador is not None:
        from . import classificacao          # importa o PyTorch so se preciso
        classificacao.classificar(caracteres, classificador, alfabetos)
    return {'prep': prep, 'vertices': vertices, 'deteccao': deteccao,
            'H': R @ H, 'retificada': reta, 'binaria': binaria,
            'grade': g, 'celulas': g['celulas'],
            'caracteres': caracteres}
