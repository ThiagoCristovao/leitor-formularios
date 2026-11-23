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
