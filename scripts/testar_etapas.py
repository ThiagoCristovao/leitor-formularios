"""Roda as etapas 1 a 4 sobre o formulario sintetico e mede o erro."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.gerar_sintetico import folha_frontal, fotografar      # noqa: E402
from src import pipeline, folha as mf                              # noqa: E402


def main():
    frontal, _ = folha_frontal()
    foto, cantos = fotografar(frontal)

    r = pipeline.processar(foto, metodo_bin='gauss')
    if r['vertices'] is None:
        print('FALHA: folha nao detectada')
        return 1

    erro = np.linalg.norm(r['vertices'] - mf.ordenar_vertices(cantos), axis=1)
    print('erro por vertice (px):', erro.round(1), '| medio:', erro.mean().round(2))

    vis = foto.copy()
    cv2.polylines(vis, [r['vertices'].astype(int)], True, (0, 255, 0), 3)
    cv2.imwrite('saidas/etapa2_deteccao.png', vis)
    cv2.imwrite('saidas/etapa3_retificada.png', r['retificada'])
    cv2.imwrite('saidas/etapa4_binaria.png', r['binaria'])
    print('retificada:', r['retificada'].shape[:2])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
