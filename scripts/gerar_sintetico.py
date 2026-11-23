"""Gera um formulario sintetico 'fotografado' em perspectiva.

Serve para validar as etapas 1 a 4 antes de a base real estar pronta:
conhecemos os vertices verdadeiros, entao da para medir o erro da deteccao.
"""

import cv2
import numpy as np

LARG, ALT = 760, 1000          # folha em vista frontal
CAMPOS = ['MATRICULA', 'IDADE', 'TURMA', 'NOTA']
VALORES = ['2368072', '23', '7', '95']


def folha_frontal():
    """Desenha o formulario em vista frontal e devolve a imagem e as celulas."""
    img = np.full((ALT, LARG, 3), 252, np.uint8)
    cv2.putText(img, 'FORMULARIO DE CADASTRO', (90, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)

    celulas, y = [], 170
    for campo, valor in zip(CAMPOS, VALORES):
        cv2.putText(img, campo, (70, y + 42), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (20, 20, 20), 2)
        x = 330
        for d in valor:                       # uma caixa por digito
            cv2.rectangle(img, (x, y), (x + 55, y + 60), (20, 20, 20), 2)
            cv2.putText(img, d, (x + 16, y + 46), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1, (30, 30, 90), 2)
            celulas.append((x, y, 55, 60))
            x += 60
        y += 110
    return img, celulas


def fotografar(frontal, semente=0):
    """Aplica homografia, gradiente de iluminacao e ruido."""
    rng = np.random.default_rng(semente)
    H_img, W_img = 1280, 960
    fundo = np.full((H_img, W_img, 3), 70, np.uint8)
    fundo += rng.integers(0, 25, fundo.shape, dtype=np.int16).astype(np.uint8)

    src = np.float32([[0, 0], [LARG - 1, 0], [LARG - 1, ALT - 1], [0, ALT - 1]])
    dst = np.float32([[150, 120], [820, 60], [880, 1120], [90, 1030]])
    dst += rng.normal(0, 8, dst.shape).astype(np.float32)

    M = cv2.getPerspectiveTransform(src, dst)
    foto = cv2.warpPerspective(frontal, M, (W_img, H_img), dst=fundo.copy(),
                               borderMode=cv2.BORDER_TRANSPARENT)

    # iluminacao nao uniforme (mais clara a esquerda) e ruido do sensor
    gx = np.linspace(1.25, 0.6, W_img, dtype=np.float32)
    foto = np.clip(foto * gx[None, :, None], 0, 255).astype(np.uint8)
    foto = np.clip(foto.astype(np.int16)
                   + rng.normal(0, 6, foto.shape), 0, 255).astype(np.uint8)
    return foto, dst


if __name__ == '__main__':
    frontal, _ = folha_frontal()
    foto, cantos = fotografar(frontal)
    cv2.imwrite('saidas/sintetico_frontal.png', frontal)
    cv2.imwrite('saidas/sintetico_foto.png', foto)
    print('cantos verdadeiros:\n', cantos.round(1))
