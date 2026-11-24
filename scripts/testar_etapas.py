"""Roda as etapas 1 a 6 sobre o formulario sintetico e mede o erro.

Uso:  python scripts/testar_etapas.py [n_sementes]

A semente 0 gera as imagens intermediarias em saidas/ para cada tipo de
digito. Com n_sementes > 1, repete o teste com outras perspectivas, ruidos e
caligrafias e imprime um resumo por cenario. Tipos de digito:

- impresso: os digitos fixos de VALORES, em fonte impressa;
- fontes: caligrafia simulada com fontes Hershey, digitos sorteados;
- manuscrito: escrita a mao real (conjunto de teste do MNIST), digitos
  sorteados. Exige data/mnist/ (ver README); sem ele, o cenario e pulado.

Sem falhas, os cenarios sao obrigatorios, com os limiares de LIMIARES:
fracao de folhas com a grade completa, de celulas com vazia/preenchida
correta e de caracteres com IoU >= 0,7 com o gabarito. Impresso e fontes
exigem grade e vazia/preenchida perfeitas. O manuscrito real tolera poucos
casos ambiguos por natureza (um "7" cuja barra liga as duas paredes da caixa
vira linha da tabela; ver README). Com falhas (25 quadrados de 4x4 px
apagados nas linhas, cerca de dois por celula) e estresse, so informativo.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.gerar_sintetico import (ALT, CAMPOS, LARG, VALORES,   # noqa: E402
                                     folha_frontal, fotografar)
from src import pipeline, folha as mf, grade, segmentacao, mnist  # noqa: E402

IOU_MIN = 0.7
#             grade completa, vazia/preenchida, caracteres IoU >= IOU_MIN
LIMIARES = {'impresso': (1.0, 1.0, 0.99),
            'fontes': (1.0, 1.0, 0.99),
            'manuscrito': (0.95, 0.995, 0.99)}
N_FALHAS = 25
LINHAS_ESP = [len(v) for v in VALORES]
_MNIST = {}


def gerar_folha(modo, semente):
    """Folha frontal do tipo de digito `modo` ('impresso', 'fontes', 'manuscrito')."""
    if modo == 'impresso':
        return folha_frontal(False, semente)
    if modo == 'manuscrito' and 'teste' not in _MNIST:
        _MNIST['teste'] = mnist.carregar_mnist('test')
    return folha_frontal(True, semente, aleatorio=True,
                         mnist=_MNIST.get('teste') if modo == 'manuscrito' else None)


def projetar(caixas, cantos, H):
    """Leva caixas da vista frontal para a imagem retificada (H . M)."""
    src = np.float32([[0, 0], [LARG - 1, 0], [LARG - 1, ALT - 1], [0, ALT - 1]])
    T = H @ cv2.getPerspectiveTransform(src, np.float32(cantos))
    saida = []
    for c in caixas:
        if c is None:
            saida.append(None)
            continue
        x, y, w, h = c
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


def centro(c):
    return np.array([c[0] + c[2] / 2, c[1] + c[3] / 2])


def associar(detectadas, esperadas):
    """Para cada celula esperada, o indice da detectada de maior IoU (ou None)."""
    pares = []
    for e in esperadas:
        k = max(range(len(detectadas)), key=lambda i: iou(detectadas[i], e),
                default=None)
        pares.append(k if k is not None and iou(detectadas[k], e) >= IOU_MIN
                     else None)
    return pares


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


def salvar_imagens(prefixo, foto, r, esperadas, caract_esp):
    g = r['grade']
    vis = foto.copy()
    cv2.polylines(vis, [r['vertices'].astype(int)], True, (0, 255, 0), 3)
    cv2.imwrite(f'saidas/{prefixo}etapa2_deteccao.png', vis)
    cv2.imwrite(f'saidas/{prefixo}etapa3_retificada.png', r['retificada'])
    cv2.imwrite(f'saidas/{prefixo}etapa4_binaria.png', r['binaria'])
    cv2.imwrite(f'saidas/{prefixo}etapa5a_linhas.png', g['linhas_h'] | g['linhas_v'])
    cv2.imwrite(f'saidas/{prefixo}etapa5b_grade.png', g['grade'])

    # celulas (verde) e caracteres (azul) detectados; gabarito em vermelho
    vis = r['retificada'].copy()
    for c in esperadas + [c for c in caract_esp if c is not None]:
        x, y, w, h = map(int, c)
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 1)
    for i, linha in enumerate(r['caracteres']):
        for j, s in enumerate(linha):
            x, y, w, h = s['celula']
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), 2)
            cv2.putText(vis, f'{i}.{j}', (x + 2, y + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 0, 0), 1)
            if s['caixa']:
                x, y, w, h = s['caixa']
                cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 120, 0), 1)
    cv2.imwrite(f'saidas/{prefixo}etapa5c_celulas.png', vis)

    # mosaico dos caracteres normalizados 28x28, uma linha por campo
    vazio = np.full((28, 28), 60, np.uint8)
    n_col = max(len(l) for l in r['caracteres'])
    linhas = []
    for linha in r['caracteres']:
        tiles = [s['normalizado'] if not s['vazia'] else vazio for s in linha]
        tiles += [np.zeros((28, 28), np.uint8)] * (n_col - len(tiles))
        linhas.append(np.hstack([np.pad(t, 2, constant_values=128) for t in tiles]))
    mosaico = cv2.resize(np.vstack(linhas), None, fx=4, fy=4,
                         interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(f'saidas/{prefixo}etapa6_caracteres.png', mosaico)


def rodar(semente, modo='impresso', falhas=0, salvar=None):
    frontal, celulas_gt, digitos_gt = gerar_folha(modo, semente)
    foto, cantos = fotografar(frontal, semente)

    r = pipeline.processar(foto, metodo_bin='gauss')
    if r['vertices'] is None:
        return None
    if falhas:
        r['binaria'] = abrir_falhas(r['binaria'], falhas, semente)
        r['grade'] = grade.localizar(r['binaria'])
        r['celulas'] = r['grade']['celulas']
        r['caracteres'] = segmentacao.segmentar(r['binaria'], r['celulas'])

    erro_v = np.linalg.norm(r['vertices'] - mf.ordenar_vertices(cantos), axis=1)
    detectadas = [c for linha in r['celulas'] for c in linha]
    segs = [s for linha in r['caracteres'] for s in linha]
    esperadas = projetar(celulas_gt, cantos, r['H'])
    caract_esp = projetar([c for _, c in digitos_gt], cantos, r['H'])
    pares = associar(detectadas, esperadas)

    # etapa 5
    ious_cel = [iou(detectadas[k], e) for k, e in zip(pares, esperadas)
                if k is not None]
    dists = [np.linalg.norm(centro(detectadas[k]) - centro(e))
             for k, e in zip(pares, esperadas) if k is not None]

    # etapa 6: so nas celulas que a etapa 5 encontrou
    vazia_ok, vazia_tot, ious_car = 0, 0, []
    for k, ce in zip(pares, caract_esp):
        if k is None:
            continue
        s = segs[k]
        vazia_tot += 1
        vazia_ok += s['vazia'] == (ce is None)
        if ce is not None and not s['vazia']:
            ious_car.append(iou(s['caixa'], ce))

    if salvar is not None:
        salvar_imagens(salvar, foto, r, esperadas, caract_esp)

    acertos = sum(k is not None for k in pares)
    por_linha = [len(l) for l in r['celulas']]
    return {'erro_v': erro_v, 'n_det': len(detectadas), 'n_esp': len(esperadas),
            'acertos': acertos, 'ious': np.array(ious_cel), 'dists': np.array(dists),
            'por_linha': por_linha,
            'grade_ok': acertos == len(esperadas) == len(detectadas)
            and por_linha == LINHAS_ESP,
            'vazia_ok': vazia_ok, 'vazia_tot': vazia_tot,
            'ious_car': np.array(ious_car),
            'n_preenchidas': sum(d is not None for d, _ in digitos_gt),
            'retificada': r['retificada'].shape[:2]}


def relatorio_semente(titulo, r):
    print(f'== {titulo} ==')
    print('erro por vertice (px):', r['erro_v'].round(1),
          '| medio:', r['erro_v'].mean().round(2), '| retificada:', r['retificada'])
    print(f"etapa 5: {r['n_det']} celulas detectadas, {r['n_esp']} esperadas, "
          f"{r['acertos']} com IoU >= {IOU_MIN} | por linha: {r['por_linha']} "
          f"(esperado {LINHAS_ESP}: {', '.join(CAMPOS)})")
    if r['acertos']:
        print(f"         IoU medio {r['ious'].mean():.3f} | "
              f"erro medio de centro {r['dists'].mean():.2f} px")
    ic = r['ious_car']
    print(f"etapa 6: vazia/preenchida correta em {r['vazia_ok']}/{r['vazia_tot']} | "
          f"caracteres com IoU >= {IOU_MIN}: {np.sum(ic >= IOU_MIN)}/{r['n_preenchidas']}"
          + (f" | IoU medio {ic.mean():.3f}" if len(ic) else ''))


def resumo(n, modo, falhas):
    res = [rodar(s, modo, falhas) for s in range(n)]
    validos = [x for x in res if x is not None]
    grade_ok = sum(x['grade_ok'] for x in validos)
    vok = sum(x['vazia_ok'] for x in validos)
    vtot = sum(x['vazia_tot'] for x in validos)
    ic = np.concatenate([x['ious_car'] for x in validos])
    npre = sum(x['n_preenchidas'] for x in validos)
    car_ok = int(np.sum(ic >= IOU_MIN))
    titulo = modo + (f', {falhas} falhas nas linhas' if falhas else '')
    print(f'{titulo:32s} folha {len(validos)}/{n} | grade completa {grade_ok}/{n} | '
          f'vazia/preenchida {vok}/{vtot} | caracteres IoU >= {IOU_MIN} '
          f'{car_ok}/{npre} (IoU medio {ic.mean():.3f})')
    lim_grade, lim_vazia, lim_car = LIMIARES[modo]
    return (len(validos) == n and grade_ok >= lim_grade * n
            and vok >= lim_vazia * vtot and car_ok >= lim_car * npre)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    Path('saidas').mkdir(exist_ok=True)

    modos = ['impresso', 'fontes']
    if mnist.disponivel():
        modos.append('manuscrito')
    else:
        print('aviso: data/mnist/ ausente, cenario manuscrito pulado\n')

    ok = True
    for modo in modos:
        r = rodar(0, modo, salvar='' if modo == 'impresso' else f'{modo}_')
        if r is None:
            print('FALHA: folha nao detectada')
            return 1
        relatorio_semente(f'{modo}, semente 0', r)
        ok &= (r['grade_ok'] and r['vazia_ok'] == r['vazia_tot']
               and np.sum(r['ious_car'] >= IOU_MIN) == r['n_preenchidas'])

    if n > 1:
        print(f'\nresumo em {n} sementes:')
        for modo in modos:
            ok &= resumo(n, modo, 0)
        print('estresse (informativo):')
        for modo in modos:
            resumo(n, modo, N_FALHAS)

    print('\nOK' if ok else '\nFALHA')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
