"""Mede a leitura de uma base rotulada (etapa 8).

Uso:
    python scripts/avaliar_base.py                      # base real
    python scripts/avaliar_base.py --base saidas/base_sintetica

Base real: fotos em data/brutas/ e rotulos em data/rotulos/rotulos.csv. Com
--base PASTA, usa PASTA/fotos/ e PASTA/rotulos.csv (formato gerado por
`gerar_sintetico.py --base`). O CSV tem a coluna `arquivo` e uma coluna por
campo, um caractere por caixa, "_" para caixa em branco.

Para cada classificador, imprime:
- acuracia por campo (todos os digitos certos), CER e acuracia por caixa;
- fracao de campos marcados para revisao e acuracia dos aceitos;
- erros nao sinalizados (campos errados aceitos sem revisao), por campo lido;
- o menor limiar de confianca cujos campos aceitos atingem a acuracia alvo.

Grava saidas/etapa8_cobertura.png (curva cobertura x acuracia) e
saidas/etapa8_relatorio.json (cada campo de cada folha, com motivos).
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                    # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classificacao, pipeline, saida                     # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
ALVO = 0.995
LIMIARES_CURVA = np.round(np.arange(0.30, 1.0001, 0.01), 2)


def carregar_base(args):
    if args.base:
        fotos, rotulos = Path(args.base) / 'fotos', Path(args.base) / 'rotulos.csv'
    else:
        fotos, rotulos = RAIZ / 'data' / 'brutas', RAIZ / 'data' / 'rotulos' / 'rotulos.csv'
    if not rotulos.exists():
        sys.exit(f'rotulos nao encontrados: {rotulos}')
    rot = saida.ler_rotulos(rotulos)
    pares, faltando = [], []
    for nome, campos in rot.items():
        caminho = fotos / nome
        (pares if caminho.exists() else faltando).append((caminho, campos))
    if faltando:
        print(f'aviso: {len(faltando)} rotulo(s) sem foto, ex.: {faltando[0][0]}')
    sem_rotulo = {p.name for p in fotos.iterdir()
                  if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}} - set(rot)
    if sem_rotulo:
        print(f'aviso: {len(sem_rotulo)} foto(s) sem rotulo, ex.: {sorted(sem_rotulo)[0]}')
    return sorted(pares)


def limiar_para(curva, alvo):
    """Menor limiar cujos campos aceitos atingem a acuracia alvo."""
    for t, cob, acc in curva:
        if not np.isnan(acc) and acc >= alvo:
            return t, cob, acc
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--base', metavar='PASTA')
    ap.add_argument('--classificadores', default='template,mlp,cnn')
    args = ap.parse_args()

    pares = carregar_base(args)
    print(f'{len(pares)} folhas rotuladas')
    clfs = [classificacao.carregar(n) for n in args.classificadores.split(',')]
    # a base sintetica tem digitos em todos os campos, inclusive na TURMA
    alfabetos = saida.ALFABETOS_SINTETICO if args.base else None

    # etapas 1 a 6 uma vez por foto; a 7 e a 8 por classificador
    resultados = []
    for caminho, _ in pares:
        r = pipeline.processar(cv2.imread(str(caminho)))
        resultados.append(r)
    nao_detectadas = sum(r['vertices'] is None for r in resultados)

    relatorio = {'folhas': len(pares), 'folhas_nao_detectadas': nao_detectadas,
                 'classificadores': {}}
    fig, eixo = plt.subplots(figsize=(7, 5))
    print(f'folha nao detectada em {nao_detectadas}\n')
    print(f'{"":10s} {"campo":>7s} {"CER":>7s} {"caixa":>7s} {"revisar":>8s} '
          f'{"aceitos":>8s} {"erro nao":>9s} {"erros pegos":>12s}')
    print(f'{"":10s} {"certo":>7s} {"":>7s} {"certa":>7s} {"":>8s} '
          f'{"certos":>8s} {"sinaliz.":>9s} {"na revisao":>12s}')

    for clf in clfs:
        comps, folhas = [], []
        for (caminho, rot), r in zip(pares, resultados):
            if r['vertices'] is not None:
                classificacao.classificar(r['caracteres'], clf, alfabetos)
            est = saida.estruturar(r, classificador=clf)
            c = saida.comparar(est, rot)
            comps.append(c)
            folhas.append({'arquivo': caminho.name, 'campos': [
                {**ci, 'motivos': est['campos'][ci['campo']]['motivos'],
                 'caixas_lidas': est['campos'][ci['campo']]['caixas'],
                 'caixas_verdade': rot[ci['campo']]} for ci in c]})
        m = saida.agregar(comps)
        curva = saida.curva_cobertura(comps, LIMIARES_CURVA)
        sugerido = limiar_para(curva, ALVO)
        pct = lambda v: f'{100 * v:6.1f}%' if v is not None else '    -  '
        print(f'{clf.nome:10s} {pct(m["acuracia_campo"])} {pct(m["cer"])} '
              f'{pct(m["acuracia_caixa"])} {pct(m["revisar"]):>8s} '
              f'{pct(m["acuracia_aceitos"]):>8s} {pct(m["erros_nao_sinalizados"]):>9s} '
              f'{pct(m["erros_pegos_na_revisao"]):>12s}')

        limiar_atual = saida.LIMIARES.get(clf.nome, saida.LIMIAR_PADRAO)
        relatorio['classificadores'][clf.nome] = {
            'metricas': m, 'limiar': limiar_atual,
            'limiar_sugerido': None if sugerido is None else
            {'limiar': sugerido[0], 'cobertura': sugerido[1], 'acuracia': sugerido[2]},
            'curva': [{'limiar': t, 'cobertura': cob,
                       'acuracia': None if np.isnan(a) else a} for t, cob, a in curva],
            'folhas': folhas}

        cob = [p[1] for p in curva]
        acc = [p[2] for p in curva]
        linha, = eixo.plot(cob, acc, label=clf.nome)
        if limiar_atual is not None:
            t, cb, ac = min(curva, key=lambda p: abs(p[0] - limiar_atual))
            eixo.plot([cb], [ac], 'o', color=linha.get_color())
            eixo.annotate(f'{t:.2f}', (cb, ac), textcoords='offset points',
                          xytext=(4, -12), fontsize=8, color=linha.get_color())

    print('\nlimiar de confianca para acuracia dos aceitos >= '
          f'{100 * ALVO:.1f}% (so confianca; outros motivos de revisao a parte):')
    for nome, d in relatorio['classificadores'].items():
        s = d['limiar_sugerido']
        txt = (f'{s["limiar"]:.2f} -> aceita {100 * s["cobertura"]:.1f}% dos campos'
               if s else 'nenhum limiar atinge o alvo')
        atual = f'{d["limiar"]:.2f}' if d['limiar'] is not None else '  - '
        print(f'  {nome:10s} atual {atual} | sugerido {txt}')

    eixo.set_xlabel('fracao de campos aceitos sem revisao (cobertura)')
    eixo.set_ylabel('acuracia dos campos aceitos')
    eixo.set_title('Cobertura x acuracia por limiar de confianca '
                   '(ponto = limiar atual)', fontsize=10)
    eixo.axhline(ALVO, color='gray', lw=0.8, ls='--')
    eixo.grid(alpha=0.3)
    eixo.legend()
    Path('saidas').mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig('saidas/etapa8_cobertura.png', dpi=110)
    Path('saidas/etapa8_relatorio.json').write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=1, default=float) + '\n',
        encoding='utf-8')
    print('\ncurva em saidas/etapa8_cobertura.png; '
          'detalhes por campo em saidas/etapa8_relatorio.json')


if __name__ == '__main__':
    main()
