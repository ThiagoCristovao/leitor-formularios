"""Le formularios fotografados e devolve os campos em JSON (etapas 1 a 8).

Uso:
    python scripts/ler_formulario.py foto1.jpg [foto2.jpg ...]
        [--classificador cnn|mlp|template] [--limiar 0.9]
        [--saida leitura.json] [--visualizar pasta/]

Sem --saida, imprime o JSON na tela. Cada folha traz, por campo, o valor lido,
as caixas ("_" = em branco), a confianca de cada digito e se o campo precisa
de revisao, com os motivos. Com --visualizar, grava a folha retificada com as
celulas e as leituras desenhadas (vermelho = revisar).
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classificacao, pipeline, saida                     # noqa: E402


def desenhar(resultado, estrutura):
    vis = resultado['retificada'].copy()
    revisar = {nome for nome, c in estrutura['campos'].items() if c['revisar']}
    linhas = resultado['caracteres']
    campo_linha = saida.associar_linhas([len(l) for l in linhas])
    for (nome, _), k in zip(saida.LAYOUT, campo_linha):
        if k is None:
            continue
        cor = (0, 0, 230) if nome in revisar else (0, 170, 0)
        for c in linhas[k]:
            x, y, w, h = c['celula']
            cv2.rectangle(vis, (x, y), (x + w, y + h), cor, 2)
            if not c['vazia']:
                cv2.putText(vis, str(c['rotulo']), (x + 3, y + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, cor, 2)
        x, y, _, _ = linhas[k][0]['celula']
        valor = estrutura['campos'][nome]['valor'] or ''
        cv2.putText(vis, f'{nome}: {valor}', (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)
    return vis


def ler(caminhos, clf, limiar=None, pasta_vis=None):
    leituras = []
    for caminho in caminhos:
        img = cv2.imread(str(caminho))
        if img is None:
            leituras.append({'arquivo': str(caminho), 'erro': 'imagem ilegivel'})
            continue
        r = pipeline.processar(img, classificador=clf)
        est = saida.estruturar(r, limiar=limiar, classificador=clf)
        leituras.append({'arquivo': str(caminho), 'classificador': clf.nome, **est})
        if pasta_vis and est['folha_detectada']:
            Path(pasta_vis).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(pasta_vis) / (Path(caminho).stem + '_leitura.png')),
                        desenhar(r, est))
    return leituras


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('imagens', nargs='+')
    ap.add_argument('--classificador', default='cnn', choices=('cnn', 'mlp', 'template'))
    ap.add_argument('--limiar', type=float, default=None,
                    help='confianca minima por digito (padrao: saida.LIMIARES)')
    ap.add_argument('--saida', help='grava o JSON neste arquivo')
    ap.add_argument('--visualizar', metavar='PASTA')
    args = ap.parse_args()

    clf = classificacao.carregar(args.classificador)
    leituras = ler(args.imagens, clf, args.limiar, args.visualizar)
    texto = json.dumps(leituras if len(leituras) > 1 else leituras[0],
                       ensure_ascii=False, indent=2)
    if args.saida:
        Path(args.saida).write_text(texto + '\n', encoding='utf-8')
        n_rev = sum(l.get('revisar', True) for l in leituras)
        print(f'{len(leituras)} folha(s) lida(s), {n_rev} com campos a revisar; '
              f'JSON em {args.saida}')
    else:
        print(texto)


if __name__ == '__main__':
    main()
