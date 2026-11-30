"""Etapas 2 e 3 - deteccao da folha e retificacao (aulas 3.C, 3.D, 4.B)."""

import cv2
import numpy as np


def ordenar_vertices(pts):
    """Ordena 4 pontos como [sup-esq, sup-dir, inf-dir, inf-esq]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    soma, dif = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(soma)], pts[np.argmin(dif)],
                     pts[np.argmax(soma)], pts[np.argmax(dif)]], dtype=np.float32)


def detectar_folha(img_prep, area_min_frac=0.15):
    """Canny + findContours + approxPolyDP: devolve os 4 vertices da pagina."""
    bordas = cv2.Canny(img_prep, 50, 150)
    bordas = cv2.dilate(bordas, np.ones((3, 3), np.uint8), iterations=1)

    contornos, _ = cv2.findContours(bordas, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    area_img = img_prep.shape[0] * img_prep.shape[1]
    for cnt in sorted(contornos, key=cv2.contourArea, reverse=True)[:10]:
        if cv2.contourArea(cnt) < area_min_frac * area_img:
            break
        aprox = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        if len(aprox) == 4 and cv2.isContourConvex(aprox):
            return ordenar_vertices(aprox)
    return None


def detectar_folha_brilho(img_cinza, area_min_frac=0.15, k_morf=15):
    """Alternativa a `detectar_folha` para fundos com textura ou desordem.

    Nas fotos reais, a borda da folha costuma se emendar no Canny com o que
    esta em volta (roupa, mesa, outras folhas) e o contorno externo deixa de
    ser um quadrilatero. Aqui a folha e segmentada pelo brilho: Otsu separa
    papel e fundo, abertura e fechamento removem texto e manchas, e o maior
    componente claro vira um quadrilatero pelo fecho convexo + approxPolyDP
    (com tolerancia crescente). Uma folha cortada pela borda da foto ainda
    gera um quadrilatero, mas a homografia fica aproximada.
    """
    g = cv2.GaussianBlur(img_cinza, (9, 9), 0)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = np.ones((k_morf, k_morf), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    contornos, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    casco = cv2.convexHull(max(contornos, key=cv2.contourArea))
    if cv2.contourArea(casco) < area_min_frac * m.shape[0] * m.shape[1]:
        return None
    for eps in (0.02, 0.03, 0.04, 0.05):
        aprox = cv2.approxPolyDP(casco, eps * cv2.arcLength(casco, True), True)
        if len(aprox) == 4:
            return ordenar_vertices(aprox)
    return None


def dimensoes_destino(v):
    """Estima largura e altura da folha a partir dos lados do quadrilatero."""
    se, sd, id_, ie = v
    larg = int(max(np.linalg.norm(sd - se), np.linalg.norm(id_ - ie)))
    alt = int(max(np.linalg.norm(ie - se), np.linalg.norm(id_ - sd)))
    return max(larg, 1), max(alt, 1)


def retificar(img, vertices, tam=None):
    """Aplica a homografia que leva a folha a uma vista frontal."""
    larg, alt = tam if tam else dimensoes_destino(vertices)
    destino = np.array([[0, 0], [larg - 1, 0], [larg - 1, alt - 1], [0, alt - 1]],
                       dtype=np.float32)
    H = cv2.getPerspectiveTransform(vertices, destino)
    return cv2.warpPerspective(img, H, (larg, alt), flags=cv2.INTER_CUBIC), H
