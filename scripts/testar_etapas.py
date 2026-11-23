"""Roda as etapas 1 a 5 sobre o formulario sintetico e mede o erro.

Uso:  python scripts/testar_etapas.py [n_sementes]

A semente 0 gera as imagens intermediarias em saidas/. Com n_sementes > 1,
repete o teste com outras perspectivas e ruidos e imprime um resumo, com e
sem falhas artificiais nas linhas da tabela.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.gerar_sintetico import (ALT, CAMPOS, LARG, VALORES,   # noqa: E402
                                     folha_frontal, fotografar)
from src import pipeline, folha as mf, grade                             # noqa: E402

IOU_MIN = 0.7
N_FALHAS = 25          # falhas de 4x4 px abertas nas linhas (~2 por celula)


def celulas_esperadas(celulas, cantos, H):
    """Leva as celulas da vista frontal para a imagem retificada (H . M)."""
    src = np.float32([[0, 0], [LARG - 1, 0], [LARG - 1, ALT - 1], [0, ALT - 1]])
    T = H @ cv2.getPerspectiveTransform(src, np.float32(cantos))
    saida = []
    for x, y, w, h in celulas:
        p = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
        q = cv2.perspectiveTransform(p[None], T)[0]
        x0, y0 = q.min(axis=0)
        x1, y1 = q.max(axis=0)
        saida.append((x0, y0, x1 - x0, y1 - y0))
    return saida


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)


def avaliar_grade(detectadas, esperadas):
    """Associa cada celula esperada a detectada de maior IoU."""
    ious, dists = [], []
    for e in esperadas:
        melhor = max(detectadas, key=lambda d: iou(d, e), default=None)
        if melhor is None or iou(melhor, e) < IOU_MIN:
            continue
        ious.append(iou(melhor, e))
        ce = np.array([e[0] + e[2] / 2, e[1] + e[3] / 2])
        cd = np.array([melhor[0] + melhor[2] / 2, melhor[1] + melhor[3] / 2])
        dists.append(np.linalg.norm(ce - cd))
    return len(ious), np.array(ious), np.array(dists)


def abrir_falhas(binaria, n, semente):
    """Apaga n quadrados de 4x4 px sobre as linhas da tabela.

    Simula caneta ou impressora falhando: testa se a etapa 5 reconstroi a
    grade a partir de linhas interrompidas.
    """
    linhas = grade.realcar_linhas(grade.limpar_margem(binaria))
    ys, xs = np.nonzero(linhas[0] | linhas[1])
    b = binaria.copy()
    for i in np.random.default_rng(semente).choice(len(ys), n, replace=False):
        b[ys[i] - 2:ys[i] + 2, xs[i] - 2:xs[i] + 2] = 0
    return b


def rodar(semente, salvar=False, falhas=0):
    frontal, celulas_gt = folha_frontal()
    foto, cantos = fotografar(frontal, semente)

    r = pipeline.processar(foto, metodo_bin='gauss')
    if r['vertices'] is None:
        return None
    if falhas:
        r['binaria'] = abrir_falhas(r['binaria'], falhas, semente)
        r['grade'] = grade.localizar(r['binaria'])
        r['celulas'] = r['grade']['celulas']

    erro_v = np.linalg.norm(r['vertices'] - mf.ordenar_vertices(cantos), axis=1)
    detectadas = [c for linha in r['celulas'] for c in linha]
    esperadas = celulas_esperadas(celulas_gt, cantos, r['H'])
    acertos, ious, dists = avaliar_grade(detectadas, esperadas)

    if salvar:
        g = r['grade']
        vis = foto.copy()
        cv2.polylines(vis, [r['vertices'].astype(int)], True, (0, 255, 0), 3)
        cv2.imwrite('saidas/etapa2_deteccao.png', vis)
        cv2.imwrite('saidas/etapa3_retificada.png', r['retificada'])
        cv2.imwrite('saidas/etapa4_binaria.png', r['binaria'])
        cv2.imwrite('saidas/etapa5a_linhas.png', g['linhas_h'] | g['linhas_v'])
        cv2.imwrite('saidas/etapa5b_grade.png', g['grade'])

        vis = r['retificada'].copy()
        for x, y, w, h in esperadas:
            cv2.rectangle(vis, (int(x), int(y)), (int(x + w), int(y + h)),
                          (0, 0, 255), 1)
        for i, linha in enumerate(r['celulas']):
            for j, (x, y, w, h) in enumerate(linha):
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), 2)
                cv2.putText(vis, f'{i}.{j}', (x + 2, y + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 0, 0), 1)
        cv2.imwrite('saidas/etapa5c_celulas.png', vis)

    return {'erro_v': erro_v, 'n_det': len(detectadas), 'n_esp': len(esperadas),
            'acertos': acertos, 'ious': ious, 'dists': dists,
            'por_linha': [len(l) for l in r['celulas']],
            'retificada': r['retificada'].shape[:2]}


def main():
    n_sementes = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    Path('saidas').mkdir(exist_ok=True)

    linhas_esp = [len(v) for v in VALORES]

    r = rodar(0, salvar=True)
    if r is None:
        print('FALHA: folha nao detectada')
        return 1
    print('erro por vertice (px):', r['erro_v'].round(1),
          '| medio:', r['erro_v'].mean().round(2))
    print('retificada:', r['retificada'])
    print(f"celulas: {r['n_det']} detectadas, {r['n_esp']} esperadas, "
          f"{r['acertos']} com IoU >= {IOU_MIN}")
    print('celulas por linha:', r['por_linha'], '| esperado:', linhas_esp,
          f'({", ".join(CAMPOS)})')
    if r['acertos']:
        print(f"IoU medio: {r['ious'].mean():.3f} (min {r['ious'].min():.3f})"
              f" | erro medio de centro: {r['dists'].mean():.2f} px")
    ok = (r['acertos'] == r['n_esp'] == r['n_det']
          and r['por_linha'] == linhas_esp)

    for falhas in ((0, N_FALHAS) if n_sementes > 1 else ()):
        res = [rodar(s, falhas=falhas) for s in range(n_sementes)]
        validos = [x for x in res if x is not None]
        perfeitos = sum(x['acertos'] == x['n_esp'] == x['n_det']
                        and x['por_linha'] == linhas_esp for x in validos)
        ious = np.concatenate([x['ious'] for x in validos])
        dists = np.concatenate([x['dists'] for x in validos])
        ev = np.concatenate([x['erro_v'] for x in validos])
        titulo = f'com {falhas} falhas nas linhas' if falhas else 'linhas intactas'
        print(f'\n{n_sementes} sementes, {titulo}: folha detectada em '
              f'{len(validos)}, grade completa e sem falsos positivos em {perfeitos}')
        print(f'erro medio dos vertices: {ev.mean():.2f} px | '
              f'IoU medio: {ious.mean():.3f} | '
              f'erro medio de centro: {dists.mean():.2f} px')
        ok = ok and perfeitos == n_sementes

    print('\nOK' if ok else '\nFALHA')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
