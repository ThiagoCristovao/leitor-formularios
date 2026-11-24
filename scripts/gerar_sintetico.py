"""Gera um formulario sintetico 'fotografado' em perspectiva.

Serve para validar o pipeline antes de a base real estar pronta: conhecemos
os vertices da folha, as celulas e a caixa de cada digito, entao da para medir
o erro de cada etapa.

Por padrao os digitos sao impressos com uma fonte fixa. Com `manuscrito=True`
cada digito e desenhado com variacoes que imitam escrita a mao (fonte,
tamanho, espessura, inclinacao, posicao livre na caixa, tracos partidos) e
algumas caixas ficam em branco. Passando `mnist=(imagens, rotulos)`, os
digitos manuscritos passam a ser amostras reais de escrita a mao (use o
conjunto de teste do MNIST, que os classificadores nao viram no treino).
"""

from pathlib import Path

import cv2
import numpy as np

LARG, ALT = 760, 1000          # folha em vista frontal
CAMPOS = ['MATRICULA', 'IDADE', 'TURMA', 'NOTA']
VALORES = ['2368072', '23', '7', '95']
CEL_W, CEL_H, PASSO = 55, 60, 60   # caixa de cada digito (linha de 2 px)

FONTES_MAO = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
              cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
              cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_COMPLEX]


def digito_manuscrito(d, larg, alt, rng):
    """Mascara larg x alt com o digito `d` desenhado 'a mao'."""
    fonte = int(rng.choice(FONTES_MAO))
    if rng.random() < 0.3:
        fonte |= cv2.FONT_ITALIC
    esp = int(rng.integers(2, 5))
    (tw, th), _ = cv2.getTextSize(d, fonte, 1.0, esp)
    escala = rng.uniform(0.45, 0.85) * alt / th

    tela = np.zeros((3 * alt, 3 * larg), np.uint8)
    (tw, th), _ = cv2.getTextSize(d, fonte, escala, esp)
    cv2.putText(tela, d, ((3 * larg - tw) // 2, (3 * alt + th) // 2), fonte,
                escala, 255, esp)

    # rotacao e cisalhamento em torno do centro
    c = np.array([1.5 * larg, 1.5 * alt])
    A = cv2.getRotationMatrix2D(tuple(c), rng.uniform(-12, 12), 1.0)[:, :2]
    A = A @ np.array([[1, rng.uniform(-0.3, 0.3)], [0, 1]])
    M = np.hstack([A, (c - A @ c)[:, None]])
    tela = cv2.warpAffine(tela, M, tela.shape[::-1], flags=cv2.INTER_NEAREST)

    # tracos partidos: faixas finas apagadas atravessando o digito
    ys, xs = np.nonzero(tela)
    for _ in range(int(rng.integers(0, 3))):
        i = rng.integers(len(ys))
        ang = rng.uniform(0, np.pi)
        v = 40 * np.array([np.cos(ang), np.sin(ang)])
        p = np.array([xs[i], ys[i]])
        cv2.line(tela, tuple((p - v).astype(int)), tuple((p + v).astype(int)),
                 0, int(rng.integers(1, 3)))

    x, y, w, h = cv2.boundingRect(tela)
    glifo = tela[y:y + h, x:x + w]
    if w > larg or h > alt:                         # nao cabe: reduz
        f = min(larg / w, alt / h)
        glifo = cv2.resize(glifo, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        glifo = np.where(glifo > 127, 255, 0).astype(np.uint8)
        h, w = glifo.shape

    # posicao livre; as vezes encostado numa borda da caixa
    if rng.random() < 0.2:
        ox = int(rng.choice([0, larg - w]))
        oy = int(rng.integers(0, alt - h + 1))
    else:
        ox = int(rng.integers(0, larg - w + 1))
        oy = int(rng.integers(0, alt - h + 1))
    mascara = np.zeros((alt, larg), np.uint8)
    mascara[oy:oy + h, ox:ox + w] = glifo
    return mascara


def digito_mnist(d, larg, alt, rng, mnist):
    """Opacidade (0 a 1) larg x alt com uma amostra do MNIST da classe `d`."""
    imgs, rotulos = mnist
    amostra = imgs[rng.choice(np.flatnonzero(rotulos == int(d)))]
    x, y, w, h = cv2.boundingRect((amostra > 30).astype(np.uint8))
    glifo = amostra[y:y + h, x:x + w]

    f = rng.uniform(0.5, 0.85) * alt / h
    f = min(f, larg / w)
    glifo = cv2.resize(glifo, (max(1, round(w * f)), max(1, round(h * f))),
                       interpolation=cv2.INTER_CUBIC)
    h, w = glifo.shape
    if rng.random() < 0.2:                           # encostado numa borda
        ox = int(rng.choice([0, larg - w]))
    else:
        ox = int(rng.integers(0, larg - w + 1))
    oy = int(rng.integers(0, alt - h + 1))
    opac = np.zeros((alt, larg), np.float32)
    opac[oy:oy + h, ox:ox + w] = np.clip(glifo / 255, 0, 1)
    return opac


def folha_frontal(manuscrito=False, semente=0, p_vazia=0.15, aleatorio=False,
                  mnist=None, brancos='aleatorios'):
    """Desenha o formulario em vista frontal.

    Devolve (imagem, celulas, digitos). `celulas` sao as caixas (x, y, w, h)
    em ordem de leitura; `digitos` e alinhada a elas, com (caractere, caixa
    do digito) ou (None, None) para uma caixa em branco. Com `aleatorio`, cada
    caixa recebe um digito sorteado de 0 a 9 em vez dos de VALORES.

    `brancos` (so no modo manuscrito): 'aleatorios' deixa cada caixa em branco
    com probabilidade `p_vazia` (estressa a segmentacao); 'finais' imita o
    preenchimento real: com probabilidade `p_vazia` um campo de mais de uma
    caixa fica mais curto, com as ultimas caixas em branco.
    """
    rng = np.random.default_rng(semente)
    img = np.full((ALT, LARG, 3), 252, np.uint8)
    cv2.putText(img, 'FORMULARIO DE CADASTRO', (90, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)

    celulas, digitos, y = [], [], 170
    for campo, valor in zip(CAMPOS, VALORES):
        cv2.putText(img, campo, (70, y + 42), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (20, 20, 20), 2)
        x = 330
        if aleatorio:
            valor = ''.join(str(v) for v in rng.integers(0, 10, len(valor)))
        if manuscrito and brancos == 'finais':
            n_usadas = len(valor)
            if len(valor) > 1 and rng.random() < p_vazia:
                n_usadas = int(rng.integers(1, len(valor)))
            vazias = set(range(n_usadas, len(valor)))
        for i_caixa, d in enumerate(valor):   # uma caixa por digito
            cv2.rectangle(img, (x, y), (x + CEL_W, y + CEL_H), (20, 20, 20), 2)
            celulas.append((x, y, CEL_W, CEL_H))

            opac = np.zeros((ALT, LARG), np.float32)
            interior = (slice(y + 2, y + CEL_H - 1), slice(x + 2, x + CEL_W - 1))
            if not manuscrito:
                mascara = np.zeros((ALT, LARG), np.uint8)
                cv2.putText(mascara, d, (x + 16, y + 46),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255, 2)
                opac = mascara / 255.0
                tinta = (30, 30, 90)
            elif (i_caixa in vazias if brancos == 'finais'
                  else rng.random() < p_vazia):
                d = None
            else:
                # interior da caixa, sem a linha de 2 px
                if mnist is not None:
                    opac[interior] = digito_mnist(d, CEL_W - 3, CEL_H - 3,
                                                  rng, mnist)
                else:
                    opac[interior] = digito_manuscrito(d, CEL_W - 3, CEL_H - 3,
                                                       rng) / 255.0
                tinta = (130, 50, 20) if rng.random() < 0.5 else (30, 30, 30)

            if d is None:
                digitos.append((None, None))
            else:
                a = opac[..., None]
                img = (img * (1 - a) + np.array(tinta) * a).round().astype(np.uint8)
                digitos.append((d, cv2.boundingRect((opac > 0.5).astype(np.uint8))))
            x += PASSO
        y += 110
    return img, celulas, digitos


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


def exportar_base(pasta, n, modo='manuscrito', semente0=1000, mnist=None,
                  qualidade=90):
    """Grava uma base sintetica no formato da base real.

    pasta/fotos/sint_NNN.jpg e pasta/rotulos.csv (coluna `arquivo` e uma por
    campo; "_" marca caixa em branco). `modo`: 'impresso', 'fontes' ou
    'manuscrito' (este exige `mnist`). As sementes comecam em `semente0` para
    nao repetir as folhas dos testes.
    """
    pasta = Path(pasta)
    (pasta / 'fotos').mkdir(parents=True, exist_ok=True)
    linhas = ['arquivo,' + ','.join(CAMPOS)]
    for i in range(n):
        s = semente0 + i
        frontal, _, digitos = folha_frontal(modo != 'impresso', s,
                                            aleatorio=modo != 'impresso',
                                            mnist=mnist if modo == 'manuscrito' else None,
                                            brancos='finais')
        foto, _ = fotografar(frontal, s)
        nome = f'sint_{i:03d}.jpg'
        cv2.imwrite(str(pasta / 'fotos' / nome), foto,
                    [cv2.IMWRITE_JPEG_QUALITY, qualidade])
        valores, k = [], 0
        for v in VALORES:
            valores.append(''.join(d or '_' for d, _ in digitos[k:k + len(v)]))
            k += len(v)
        linhas.append(nome + ',' + ','.join(valores))
    (pasta / 'rotulos.csv').write_text('\n'.join(linhas) + '\n', encoding='utf-8')
    return pasta


if __name__ == '__main__':
    import argparse
    import sys

    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--base', metavar='PASTA',
                    help='exporta uma base sintetica (fotos JPEG + rotulos.csv)')
    ap.add_argument('-n', type=int, default=50, help='folhas na base (padrao 50)')
    ap.add_argument('--modo', default='manuscrito',
                    choices=('impresso', 'fontes', 'manuscrito'))
    ap.add_argument('--semente0', type=int, default=1000,
                    help='primeira semente (use faixas diferentes para '
                         'calibracao e teste)')
    args = ap.parse_args()

    if args.base:
        mn = None
        if args.modo == 'manuscrito':
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from src.mnist import carregar_mnist
            mn = carregar_mnist('test')
        print('base gravada em', exportar_base(args.base, args.n, args.modo,
                                              args.semente0, mnist=mn))
        raise SystemExit(0)

    Path('saidas').mkdir(exist_ok=True)
    frontal, _, _ = folha_frontal()
    foto, cantos = fotografar(frontal)
    mao, _, _ = folha_frontal(manuscrito=True)
    cv2.imwrite('saidas/sintetico_manuscrito.png', mao)
    cv2.imwrite('saidas/sintetico_frontal.png', frontal)
    cv2.imwrite('saidas/sintetico_foto.png', foto)
    print('cantos verdadeiros:\n', cantos.round(1))
