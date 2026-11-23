"""Etapa 4 - binarizacao (aula 3.A)."""

import cv2


def otsu(img_cinza):
    _, b = cv2.threshold(img_cinza, 0, 255,
                         cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return b


def adaptativa_media(img_cinza, bloco=35, c=10):
    return cv2.adaptiveThreshold(img_cinza, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, bloco, c)


def adaptativa_gauss(img_cinza, bloco=35, c=10):
    return cv2.adaptiveThreshold(img_cinza, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, bloco, c)


METODOS = {'otsu': otsu, 'media': adaptativa_media, 'gauss': adaptativa_gauss}
