"""Etapa 6 - segmentacao dos caracteres (aulas 3.B e 3.C).

Entrada: a imagem binaria da folha retificada (tinta = 255) e as celulas da
etapa 5. Cada celula do formulario recebe um unico caractere, entao segmentar
e separar o caractere de tudo o que nao e ele dentro da caixa:

1. Componentes conexos (vizinhanca-8) no interior da celula.
2. Descarte de ruido (componentes muito pequenos) e de residuos da linha da
   caixa (componentes numa faixa junto a borda e compridos ao longo dela).
   Um componente na faixa mas curto so entra se estiver perto do caractere:
   pode ser o pedaco de um digito encostado na caixa.
3. Agrupamento: parte-se do maior componente e incorporam-se os que estao
   proximos dele ou que sao grandes. Assim um traco partido continua sendo
   um caractere so, e uma marca solta longe do digito fica de fora.
4. Celula vazia se sobrar pouca tinta ou se o grupo for pequeno demais.
5. Normalizacao para a etapa 7: o caractere e reduzido para caber em 20x20,
   preservando a proporcao, e centralizado pelo centro de massa numa imagem
   28x28 (a mesma convencao do MNIST).
"""

import cv2
import numpy as np

from .grade import recortar

TAM, CAIXA = 28, 20


def _distancia(a, b):
    """Distancia entre duas caixas (x0, y0, x1, y1); 0 se se tocam."""
    dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    return max(dx, dy)


def na_faixa_da_borda(caixa, shape, faixa):
    """Componente inteiro dentro de uma faixa de `faixa` px junto a borda."""
    x, y, w, h = caixa
    alt, larg = shape
    return (y + h <= faixa or y >= alt - faixa
            or x + w <= faixa or x >= larg - faixa)


def componentes_do_caractere(roi, area_min_frac=0.004, faixa_frac=0.08,
                             prox_frac=0.15, grande_frac=0.3, linha_frac=0.6):
    """Devolve a mascara so com os componentes que formam o caractere.

    Componentes na faixa junto a borda sao suspeitos de ser resto da linha da
    caixa. Sao descartados se forem compridos ao longo da borda (>= `linha_frac`
    do lado). Os demais so entram no caractere por proximidade: podem ser um
    pedaco de traco partido de um digito encostado na caixa.
    """
    alt, larg = roi.shape
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)

    area_min = max(4, area_min_frac * alt * larg)
    faixa = max(2, round(faixa_frac * min(alt, larg)))
    internos, borda = [], set()
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < area_min:
            continue                                  # ruido
        if na_faixa_da_borda((x, y, w, h), roi.shape, faixa):
            if w >= linha_frac * larg or h >= linha_frac * alt:
                continue                              # resto de linha
            borda.add(i)
        else:
            internos.append(i)
    if not internos:
        return np.zeros_like(roi)

    def caixa(i):
        x, y, w, h = stats[i, :4]
        return (x, y, x + w, y + h)

    internos.sort(key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)
    maior = stats[internos[0], cv2.CC_STAT_AREA]
    prox = prox_frac * min(alt, larg)

    grupo, g = [internos[0]], caixa(internos[0])
    restantes = internos[1:] + sorted(borda)
    mudou = True
    while mudou:                     # cresce o grupo ate estabilizar
        mudou = False
        for i in list(restantes):
            perto = _distancia(caixa(i), g) <= prox
            grande = (i not in borda
                      and stats[i, cv2.CC_STAT_AREA] >= grande_frac * maior)
            if perto or grande:
                grupo.append(i)
                restantes.remove(i)
                c = caixa(i)
                g = (min(g[0], c[0]), min(g[1], c[1]),
                     max(g[2], c[2]), max(g[3], c[3]))
                mudou = True
    return np.where(np.isin(rotulos, grupo), 255, 0).astype(np.uint8)


def normalizar(mascara, tam=TAM, caixa=CAIXA):
    """Recorta o caractere, ajusta em caixa x caixa e centraliza em tam x tam."""
    x, y, w, h = cv2.boundingRect(mascara)
    glifo = mascara[y:y + h, x:x + w].astype(np.float32)
    f = caixa / max(w, h)
    nw, nh = max(1, round(w * f)), max(1, round(h * f))
    interp = cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR
    glifo = cv2.resize(glifo, (nw, nh), interpolation=interp)

    saida = np.zeros((tam, tam), np.float32)
    ox, oy = (tam - nw) // 2, (tam - nh) // 2
    saida[oy:oy + nh, ox:ox + nw] = glifo

    # desloca para o centro de massa cair no centro da imagem
    m = cv2.moments(saida)
    if m['m00'] > 0:
        dx = np.clip(tam / 2 - m['m10'] / m['m00'], -ox, tam - nw - ox)
        dy = np.clip(tam / 2 - m['m01'] / m['m00'], -oy, tam - nh - oy)
        T = np.float32([[1, 0, dx], [0, 1, dy]])
        saida = cv2.warpAffine(saida, T, (tam, tam), flags=cv2.INTER_LINEAR)
    return np.clip(saida, 0, 255).astype(np.uint8)


def segmentar_celula(roi, tinta_min_frac=0.01, altura_min_frac=0.12):
    """Segmenta o caractere de uma celula.

    `altura_min_frac` era 0.25. Nas fotos reais, ha quem escreva com ~23% da
    altura da caixa, e esses digitos saiam como caixa vazia. As caixas vazias
    reais e sinteticas ficam sem nenhuma tinta depois do filtro de
    componentes, entao 0.12 (~2 mm numa caixa de 16 mm) ainda separa as duas.

    Devolve um dicionario com `vazia`, `caixa` (x, y, w, h no recorte, ou
    None), `mascara` (recorte limpo) e `normalizado` (28x28, ou None).
    """
    mascara = componentes_do_caractere(roi)
    alt, larg = roi.shape
    tinta = cv2.countNonZero(mascara)
    caixa = cv2.boundingRect(mascara) if tinta else None

    vazia = (tinta < tinta_min_frac * alt * larg
             or max(caixa[2], caixa[3]) < altura_min_frac * alt)
    if vazia:
        return {'vazia': True, 'caixa': None,
                'mascara': np.zeros_like(roi), 'normalizado': None}
    return {'vazia': False, 'caixa': caixa, 'mascara': mascara,
            'normalizado': normalizar(mascara)}


def segmentar(binaria, celulas, folga=2):
    """Aplica a etapa 6 a todas as celulas (lista de linhas da etapa 5).

    Devolve a mesma estrutura de linhas; em cada resultado, `caixa` esta em
    coordenadas da folha retificada.
    """
    saida = []
    for linha in celulas:
        res_linha = []
        for cx, cy, cw, ch in linha:
            r = segmentar_celula(recortar(binaria, (cx, cy, cw, ch), folga))
            if r['caixa'] is not None:
                x, y, w, h = r['caixa']
                r['caixa'] = (cx + folga + x, cy + folga + y, w, h)
            r['celula'] = (cx, cy, cw, ch)
            res_linha.append(r)
        saida.append(res_linha)
    return saida

