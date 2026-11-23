"""Etapa 5 - localizacao da grade e isolamento das celulas (aulas 3.B, 3.C, 3.D).

Entrada: imagem binaria da folha retificada (tinta = 255, fundo = 0), como a
devolvida pela etapa 4.

1. Realce das linhas: abertura morfologica com um elemento estruturante
   retangular horizontal (1 x Lh) e outro vertical (Lv x 1). So sobrevivem
   tracos mais compridos que o kernel, ou seja, as linhas da tabela; texto
   impresso, algarismos e ruido sao removidos. Um fechamento curto na mesma
   direcao, antes da abertura, emenda pequenas falhas no traco.
2. Grade: HoughLinesP sobre a mascara realcada. Os segmentos quase horizontais
   ou quase verticais sao redesenhados numa imagem limpa, o que fecha pequenas
   falhas nas linhas e nos cantos. A grade final e a uniao desse desenho com a
   mascara realcada.
3. Celulas: findContours com RETR_TREE sobre a grade redesenhada. As celulas
   sao os "buracos" (contornos com pai na hierarquia) com area, proporcao e
   retangularidade compativeis com uma caixa de preenchimento.
"""

import cv2
import numpy as np


def limpar_margem(binaria, frac=0.01):
    """Zera uma faixa junto a borda: residuo do fundo apos a homografia."""
    b = binaria.copy()
    m = max(1, int(round(frac * min(b.shape[:2]))))
    b[:m, :] = 0
    b[-m:, :] = 0
    b[:, :m] = 0
    b[:, -m:] = 0
    return b


def comprimentos_kernel(shape, div_h=25, div_v=30):
    """Comprimento dos kernels proporcional ao tamanho da folha retificada.

    Deve ficar entre o maior traco de texto (que se quer apagar) e o menor
    lado de celula (que se quer manter).
    """
    alt, larg = shape[:2]
    return max(10, larg // div_h), max(10, alt // div_v)


def _abrir_direcional(binaria, comp, horizontal):
    """Fechamento curto seguido de abertura longa, na mesma direcao.

    O fechamento (comp / 4) emenda falhas pequenas no traco - caneta ou
    impressora falhando. Sem ele, a abertura apagaria os pedacos menores que
    o kernel e uma falha de poucos pixels viraria um buraco grande na linha.
    """
    def ret(n):
        return cv2.getStructuringElement(cv2.MORPH_RECT,
                                         (n, 1) if horizontal else (1, n))
    fechada = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, ret(max(3, comp // 4)))
    return cv2.morphologyEx(fechada, cv2.MORPH_OPEN, ret(comp))


def realcar_linhas(binaria, div_h=25, div_v=30):
    """Realce por morfologia com kernels retangulares: (horizontais, verticais)."""
    lh, lv = comprimentos_kernel(binaria.shape, div_h, div_v)
    return (_abrir_direcional(binaria, lh, True),
            _abrir_direcional(binaria, lv, False))


def detectar_segmentos(mascara, comp_min, limiar=30, lacuna=6, tol_graus=10):
    """HoughLinesP + filtro de orientacao. Devolve (horizontais, verticais).

    Como a folha ja foi retificada, as linhas da tabela devem estar alinhadas
    aos eixos; segmentos inclinados alem de `tol_graus` sao descartados.
    """
    seg = cv2.HoughLinesP(mascara, 1, np.pi / 180, limiar,
                          minLineLength=comp_min, maxLineGap=lacuna)
    if seg is None:
        return np.empty((0, 4), int), np.empty((0, 4), int)

    seg = seg.reshape(-1, 4)
    dx = seg[:, 2] - seg[:, 0]
    dy = seg[:, 3] - seg[:, 1]
    ang = np.degrees(np.arctan2(np.abs(dy), np.abs(dx)))     # 0 = horizontal
    return seg[ang <= tol_graus], seg[ang >= 90 - tol_graus]


def desenhar_grade(shape, horiz, vert, espessura=3, extensao=3):
    """Redesenha os segmentos numa imagem preta.

    Cada segmento e prolongado `extensao` px nas duas pontas para garantir que
    linhas horizontais e verticais se encontrem nos cantos das celulas.
    """
    grade = np.zeros(shape[:2], np.uint8)
    for segs in (horiz, vert):
        for x1, y1, x2, y2 in segs:
            p1, p2 = np.array([x1, y1], float), np.array([x2, y2], float)
            d = p2 - p1
            n = np.linalg.norm(d)
            if n == 0:
                continue
            d *= extensao / n
            cv2.line(grade, tuple((p1 - d).round().astype(int)),
                     tuple((p2 + d).round().astype(int)), 255, espessura)
    return grade


def extrair_celulas(grade, area_min=400, area_max_frac=0.05,
                    prop_max=4.0, retang_min=0.8):
    """findContours (RETR_TREE) na grade: devolve as caixas (x, y, w, h).

    Na hierarquia, o contorno externo de cada caixa desenhada tem como filho
    o contorno do seu interior; e esse filho que interessa. Os filtros
    eliminam os vaos estreitos entre caixas vizinhas, o interior da moldura da
    pagina (grande demais) e regioes nao retangulares.
    """
    contornos, hier = cv2.findContours(grade, cv2.RETR_TREE,
                                       cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []

    area_max = area_max_frac * grade.shape[0] * grade.shape[1]
    caixas = []
    for cnt, (_, _, _, pai) in zip(contornos, hier[0]):
        if pai < 0:                               # contorno externo de tinta
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if not area_min <= area <= area_max:
            continue
        if max(w, h) / max(1, min(w, h)) > prop_max:
            continue
        if area / (w * h) < retang_min:
            continue
        caixas.append((x, y, w, h))
    return caixas


def ordenar_celulas(caixas, tol_frac=0.5):
    """Agrupa as caixas em linhas (pela coordenada y) e ordena cada linha em x.

    Duas caixas ficam na mesma linha se os centros verticais diferem menos que
    `tol_frac` da altura mediana. Devolve uma lista de linhas; cada linha e
    uma lista de caixas (x, y, w, h) da esquerda para a direita.
    """
    if not caixas:
        return []
    tol = tol_frac * np.median([h for _, _, _, h in caixas])
    linhas = []
    for c in sorted(caixas, key=lambda c: c[1] + c[3] / 2):
        cy = c[1] + c[3] / 2
        if linhas and abs(cy - linhas[-1]['cy']) <= tol:
            linhas[-1]['caixas'].append(c)
        else:
            linhas.append({'cy': cy, 'caixas': [c]})
    return [sorted(l['caixas'], key=lambda c: c[0]) for l in linhas]


def recortar(img, caixa, folga=2):
    """Recorta o interior de uma celula, afastando `folga` px das linhas."""
    x, y, w, h = caixa
    return img[y + folga:y + h - folga, x + folga:x + w - folga]


def localizar(binaria, margem=0.01, div_h=25, div_v=30):
    """Executa a etapa 5 completa e devolve os intermediarios e as celulas."""
    b = limpar_margem(binaria, margem)
    horiz, vert = realcar_linhas(b, div_h, div_v)
    lh, lv = comprimentos_kernel(b.shape, div_h, div_v)

    seg_h, _ = detectar_segmentos(horiz, lh)
    _, seg_v = detectar_segmentos(vert, lv)
    # o Hough so acrescenta: fecha falhas nas linhas, mas pode deixar frestas
    # nos cantos; a uniao com a mascara realcada garante o que foi observado
    grade = desenhar_grade(b.shape, seg_h, seg_v) | horiz | vert

    caixas = extrair_celulas(grade)
    return {'linhas_h': horiz, 'linhas_v': vert,
            'segmentos_h': seg_h, 'segmentos_v': seg_v,
            'grade': grade, 'celulas': ordenar_celulas(caixas)}
