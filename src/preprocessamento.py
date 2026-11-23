"""Etapa 1 - pre-processamento (aulas 3.A e 3.D)."""

import cv2


def cinza(img):
    """Converte BGR para escala de cinza."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def realcar(img_cinza, clip=2.0, grade=(8, 8)):
    """Equalizacao adaptativa de histograma (CLAHE)."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=grade).apply(img_cinza)


def suavizar(img, k=5):
    """Filtragem gaussiana: atenua ruido antes da deteccao de bordas."""
    return cv2.GaussianBlur(img, (k, k), 0)


def preparar(img, clip=2.0, k=5):
    """Encadeia as tres operacoes acima."""
    return suavizar(realcar(cinza(img), clip), k)
