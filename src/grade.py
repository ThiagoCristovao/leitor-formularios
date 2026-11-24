"""Etapa 5 - localizacao da grade e isolamento das celulas (aulas 3.B, 3.C, 3.D).

Entrada: imagem binaria da folha retificada (tinta = 255, fundo = 0), como a
devolvida pela etapa 4.

1. Realce das linhas: abertura morfologica com um elemento estruturante
   retangular horizontal (1 x Lh) e outro vertical (Lv x 1). So sobrevivem
   tracos mais compridos que o kernel, ou seja, as linhas da tabela; texto
   impresso, digitos manuscritos e ruido sao removidos. Em duas passadas:
   a primeira, com Lh e Lv proporcionais a folha, mede o tamanho mediano das
   celulas; a segunda usa kernels de 90% do interior mediano, para remover
   tambem tracos longos de digitos manuscritos.
2. Grade: a abertura longa perde as linhas interrompidas (cada pedaco e
   menor que o kernel). Por isso o HoughLinesP roda sobre uma abertura
   curta (1/3 do kernel), que preserva os fragmentos, e exige o comprimento
   minimo Lh / Lv com lacuna de ate 16 px: fragmentos colineares viram uma
   linha so, enquanto tracos de digito, curtos, sao rejeitados. Os segmentos
   quase horizontais ou quase verticais, com ao menos uma ponta encostada
   numa linha perpendicular (linhas da tabela terminam em cantos), sao
   redesenhados numa imagem limpa. Antes, descarta-se todo segmento que
   atravesse o interior de uma celula que a mascara realcada sozinha ja
   fecha: o Hough so serve para tapar falhas, e uma linha de verdade nunca
   passa por dentro de uma celula. Sem esse filtro, a lacuna do Hough
   emendava tracos de digitos manuscritos reais em linhas falsas.
   A grade final e a uniao desse desenho com a mascara realcada, seguida de
   um fechamento 5x5 que sela frestas nos cantos. O fechamento e seguro aqui
   porque a grade ja nao contem digitos.
3. Celulas: findContours com RETR_TREE sobre a grade. As celulas sao os
   "buracos" (contornos com pai na hierarquia) com area, proporcao e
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


def comprimentos_kernel(shape, div_h=20, div_v=24):
    """Comprimento dos kernels proporcional ao tamanho da folha retificada.

    Deve ficar entre o maior traco de texto ou digito (que se quer apagar) e
    o menor lado de celula (que se quer manter).
    """
    alt, larg = shape[:2]
    return max(10, larg // div_h), max(10, alt // div_v)


def _abrir(binaria, comp, horizontal):
    k = cv2.getStructuringElement(cv2.MORPH_RECT,
                                  (comp, 1) if horizontal else (1, comp))
    return cv2.morphologyEx(binaria, cv2.MORPH_OPEN, k)


def realcar_linhas(binaria, div_h=20, div_v=24, frac=1.0):
    """Abertura com kernels retangulares: devolve (horizontais, verticais).

    `frac` < 1 encurta os kernels (usado para obter fragmentos de linha).
    """
    lh, lv = comprimentos_kernel(binaria.shape, div_h, div_v)
    return (_abrir(binaria, max(3, int(lh * frac)), True),
            _abrir(binaria, max(3, int(lv * frac)), False))


def detectar_segmentos(mascara, comp_min, limiar=30, lacuna=16, tol_graus=10):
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


def ancorados(segs, perpendiculares, tol=8):
    """Mantem os segmentos com ao menos uma ponta encostada numa perpendicular.

    Uma linha da tabela termina num canto. Dois digitos encostados na mesma
    linha vertical, um de cada lado, podem formar uma corrida horizontal
    longa o bastante para o Hough; esse segmento falso tem as duas pontas
    soltas no interior das celulas. Basta uma ponta ancorada para nao perder
    os pedacos legitimos de uma linha partida (canto de um lado, falha do
    outro).
    """
    alt, larg = perpendiculares.shape
    def toca(x, y):
        janela = perpendiculares[max(0, y - tol):min(alt, y + tol + 1),
                                 max(0, x - tol):min(larg, x + tol + 1)]
        return cv2.countNonZero(janela) > 0
    manter = [toca(x1, y1) or toca(x2, y2) for x1, y1, x2, y2 in segs]
    return segs[np.array(manter, bool)] if len(segs) else segs


def fora_das_celulas(segs, celulas, shape, margem=5):
    """Descarta segmentos que passam pelo interior de alguma celula.

    O interior e a caixa da celula encolhida `margem` px de cada lado, para
    tolerar segmentos que correm rente a borda (a propria linha da caixa).
    """
    if not len(segs) or not celulas:
        return segs
    interior = np.zeros(shape[:2], np.uint8)
    for x, y, w, h in celulas:
        if w > 2 * margem and h > 2 * margem:
            interior[y + margem:y + h - margem, x + margem:x + w - margem] = 255
    manter = []
    for x1, y1, x2, y2 in segs:
        tela = np.zeros(shape[:2], np.uint8)
        cv2.line(tela, (int(x1), int(y1)), (int(x2), int(y2)), 255, 1)
        manter.append(cv2.countNonZero(tela & interior) == 0)
    return segs[np.array(manter, bool)]


def desenhar_grade(shape, horiz, vert, espessura=3, extensao=6):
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


def ordenar_celulas(caixas, sobrep_min=0.5):
    """Agrupa as caixas em linhas e ordena cada linha em x.

    Uma caixa entra na linha corrente se a sua faixa vertical se sobrepoe a
    da linha em ao menos `sobrep_min` da menor das duas alturas. Comparar
    faixas, e nao centros, mantem na linha uma celula que saiu encolhida ou
    deslocada. Devolve uma lista de linhas; cada linha e uma lista de caixas
    (x, y, w, h) da esquerda para a direita.
    """
    linhas = []
    for c in sorted(caixas, key=lambda c: c[1] + c[3] / 2):
        y0, y1 = c[1], c[1] + c[3]
        if linhas:
            l = linhas[-1]
            sobrep = min(y1, l['y1']) - max(y0, l['y0'])
            if sobrep >= sobrep_min * min(y1 - y0, l['y1'] - l['y0']):
                l['caixas'].append(c)
                l['y0'], l['y1'] = min(l['y0'], y0), max(l['y1'], y1)
                continue
        linhas.append({'y0': y0, 'y1': y1, 'caixas': [c]})
    return [sorted(l['caixas'], key=lambda c: c[0]) for l in linhas]


def recortar(img, caixa, folga=2):
    """Recorta o interior de uma celula, afastando `folga` px das linhas."""
    x, y, w, h = caixa
    return img[y + folga:y + h - folga, x + folga:x + w - folga]


def _passada(b, longo_h, longo_v, lh, lv, frac_curta, fech):
    """Uma passada da etapa 5 com kernels longos dados em pixels."""
    horiz = _abrir(b, longo_h, True)
    vert = _abrir(b, longo_v, False)
    frag_h = _abrir(b, max(3, int(lh * frac_curta)), True)
    frag_v = _abrir(b, max(3, int(lv * frac_curta)), False)

    seg_h, _ = detectar_segmentos(frag_h, lh)
    _, seg_v = detectar_segmentos(frag_v, lv)
    vazio = np.empty((0, 4), int)
    perp_h = vert | desenhar_grade(b.shape, vazio, seg_v)
    perp_v = horiz | desenhar_grade(b.shape, seg_h, vazio)
    seg_h, seg_v = ancorados(seg_h, perp_h), ancorados(seg_v, perp_v)

    k = np.ones((fech, fech), np.uint8)
    ja_fechadas = extrair_celulas(cv2.morphologyEx(horiz | vert, cv2.MORPH_CLOSE, k))
    seg_h = fora_das_celulas(seg_h, ja_fechadas, b.shape)
    seg_v = fora_das_celulas(seg_v, ja_fechadas, b.shape)

    grade = desenhar_grade(b.shape, seg_h, seg_v) | horiz | vert
    grade = cv2.morphologyEx(grade, cv2.MORPH_CLOSE, k)
    return {'linhas_h': horiz, 'linhas_v': vert,
            'segmentos_h': seg_h, 'segmentos_v': seg_v,
            'grade': grade, 'celulas': ordenar_celulas(extrair_celulas(grade))}


def localizar(binaria, margem=0.01, div_h=20, div_v=24, frac_curta=1 / 3,
              fech=5, frac_celula=0.9):
    """Executa a etapa 5 completa e devolve os intermediarios e as celulas.

    Duas passadas: a primeira, com kernels proporcionais a folha, so mede o
    tamanho mediano das celulas. A segunda refaz a mascara realcada com
    kernels de `frac_celula` do interior mediano. Digitos manuscritos reais
    ocupam quase toda a caixa, e um kernel proporcional a folha deixava
    passar a barra de um "7" ou a haste de um "4". O Hough continua com os
    comprimentos da primeira passada, para tapar falhas.
    """
    b = limpar_margem(binaria, margem)
    lh, lv = comprimentos_kernel(b.shape, div_h, div_v)
    r = _passada(b, lh, lv, lh, lv, frac_curta, fech)

    caixas = [c for linha in r['celulas'] for c in linha]
    if len(caixas) >= 3:
        larg = np.median([w for _, _, w, _ in caixas])
        alt = np.median([h for _, _, _, h in caixas])
        r = _passada(b, max(lh, int(frac_celula * larg)),
                     max(lv, int(frac_celula * alt)), lh, lv, frac_curta, fech)
    return r
