"""Ferramenta de rotulagem da base real, no navegador.

Uso:
    python scripts/rotular.py                  # data/brutas -> data/rotulos/rotulos.csv
    python scripts/rotular.py --sem-sugestao   # campos em branco, sem a leitura da CNN
    python scripts/rotular.py --fotos PASTA --rotulos ARQ.csv --porta 8765

Abre uma pagina local (so em 127.0.0.1). Para cada foto, mostra a folha
retificada e, por campo, o recorte de cada caixa com o digito lido pela CNN.
O campo ja vem preenchido com a leitura: basta corrigir o que estiver errado
e apertar Enter, que salva e passa para a proxima foto sem rotulo. As caixas
com confianca baixa ficam destacadas.

Cada campo tem um caractere por caixa, "_" para caixa em branco ("23_8072").
Os campos de letras (saida.ALFABETOS, a TURMA) aceitam as letras do
alfabeto do campo; minusculas sao gravadas em maiusculas.
Ao salvar, o CSV e relido e so a linha da foto e trocada, entao da para
editar o arquivo em paralelo. Fotos ja rotuladas aparecem com o rotulo salvo.

Vies de confirmacao: com a sugestao, um erro da CNN que passe despercebido
vira rotulo, e a CNN e depois medida contra ele. Confira cada recorte, nao so
os destacados. Para uma base de teste sem esse vies, use --sem-sugestao.
"""

import argparse
import base64
import html
import os
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classificacao, pipeline, saida                     # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
EXTENSOES = {'.jpg', '.jpeg', '.png'}
LARG_FOLHA = 560                # largura da folha exibida, px
ALT_RECORTE = 76                # altura de cada recorte de caixa, px
TIPOS = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png'}


def _b64(img, ext='.jpg'):
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    tipo = 'jpeg' if ext == '.jpg' else 'png'
    return f'data:image/{tipo};base64,' + base64.b64encode(buf).decode()


def _reduzir(img, larg):
    f = larg / img.shape[1]
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), f


class Base:
    """Fotos, rotulos e a leitura (em cache) de cada foto."""

    def __init__(self, fotos, rotulos, classificador, sugerir=True):
        self.pasta, self.csv = Path(fotos), Path(rotulos)
        self.fotos = sorted(p for p in self.pasta.iterdir()
                            if p.suffix.lower() in EXTENSOES)
        self.clf, self.sugerir = classificador, sugerir
        self.limiar = saida.LIMIARES.get(classificador.nome, saida.LIMIAR_PADRAO)
        self.cache = {}

    def rotulos(self):
        return saida.ler_rotulos(self.csv) if self.csv.exists() else {}

    def proxima_pendente(self, depois_de=-1):
        feitos = self.rotulos()
        n = len(self.fotos)
        for k in range(1, n + 1):
            i = (depois_de + k) % n
            if self.fotos[i].name not in feitos:
                return i
        return None

    def leitura(self, i):
        """Folha desenhada e, por campo, recortes das caixas e a sugestao."""
        if i in self.cache:
            return self.cache[i]
        img = cv2.imread(str(self.fotos[i]))
        if img is None:
            self.cache[i] = {'erro': 'nao foi possivel abrir a imagem'}
            return self.cache[i]
        r = pipeline.processar(img, classificador=self.clf)
        est = saida.estruturar(r, classificador=self.clf)

        if r['vertices'] is None:
            folha, _ = _reduzir(img, LARG_FOLHA)
            campos = [{'nome': nome, 'n': n, 'sugestao': '', 'celulas': [],
                       'motivos': est['campos'][nome]['motivos']}
                      for nome, n in saida.LAYOUT]
            self.cache[i] = {'folha': _b64(folha), 'detectada': False, 'campos': campos}
            return self.cache[i]

        reta = r['retificada']
        linhas = r['caracteres']
        campo_linha = saida.associar_linhas([len(l) for l in linhas])
        folha, f = _reduzir(reta, LARG_FOLHA)
        usadas = {k for k in campo_linha if k is not None}
        for k, linha in enumerate(linhas):         # linhas fora do layout em cinza
            if k not in usadas:
                for c in linha:
                    x, y, w, h = (round(v * f) for v in c['celula'])
                    cv2.rectangle(folha, (x, y), (x + w, y + h), (150, 150, 150), 1)

        campos = []
        for (nome, n), k in zip(saida.LAYOUT, campo_linha):
            info = est['campos'][nome]
            celulas = []
            for c in (linhas[k] if k is not None else []):
                x, y, w, h = c['celula']
                recorte = reta[y:y + h, x:x + w]
                recorte = cv2.resize(recorte, (max(1, round(w * ALT_RECORTE / h)), ALT_RECORTE),
                                     interpolation=cv2.INTER_AREA)
                baixa = not c['vazia'] and c['confianca'] < self.limiar
                celulas.append({'img': _b64(recorte, '.png'), 'vazia': c['vazia'],
                                'rotulo': c.get('rotulo'), 'confianca': c.get('confianca'),
                                'baixa': baixa})
                cor = (40, 110, 230) if baixa else (60, 160, 60)
                xs, ys, ws, hs = (round(v * f) for v in c['celula'])
                cv2.rectangle(folha, (xs, ys), (xs + ws, ys + hs), cor, 2)
            campos.append({'nome': nome, 'n': n, 'celulas': celulas,
                           'sugestao': info['caixas'] or '', 'motivos': info['motivos']})
        self.cache[i] = {'folha': _b64(folha), 'detectada': True, 'campos': campos}
        return self.cache[i]

    def validar(self, valores):
        erros = {}
        for nome, n in saida.LAYOUT:
            v = valores.get(nome, '')
            alfa = saida.alfabeto(nome)
            if not re.fullmatch(rf'[{re.escape(alfa)}_]{{{n}}}', v):
                erros[nome] = (f'"{v}": são {n} caixa(s), um caractere de '
                               f'{_resumo(alfa)} ou "_" por caixa')
        return erros

    def salvar(self, i, valores):
        """Relê o CSV, troca a linha da foto e grava de forma atomica."""
        rot = self.rotulos()
        rot[self.fotos[i].name] = {nome: valores[nome] for nome, _ in saida.LAYOUT}
        tmp = self.csv.with_name(self.csv.name + '.tmp')
        saida.escrever_rotulos(tmp, rot)
        os.replace(tmp, self.csv)


def _resumo(alfa):
    """Descreve um alfabeto para as mensagens: '0-9', 'A-Z' ou a lista."""
    if alfa == saida.DIGITOS:
        return '0-9'
    if alfa == saida.LETRAS:
        return 'A-Z'
    return ', '.join(alfa)


# ---------------------------------------------------------------- pagina

CSS = """
:root { --fundo:#f6f6f4; --cartao:#ffffff; --texto:#1d1d1b; --suave:#5f5f5a;
  --borda:#d9d9d4; --destaque:#c2570c; --ok:#2f7d3a; --erro:#b42318;
  --campo:#ffffff; --link:#1f5fbf; }
@media (prefers-color-scheme: dark) { :root { --fundo:#171716; --cartao:#222220;
  --texto:#ececea; --suave:#a5a5a0; --borda:#3a3a37; --destaque:#f0883e;
  --ok:#6cc97a; --erro:#ff7b72; --campo:#2b2b29; --link:#79a8f0; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--fundo); color:var(--texto);
  font:15px/1.45 system-ui, sans-serif; }
a { color:var(--link); }
header { display:flex; flex-wrap:wrap; gap:8px 20px; align-items:baseline;
  padding:12px 16px; border-bottom:1px solid var(--borda); background:var(--cartao); }
header h1 { font-size:17px; margin:0; }
header .nav { margin-left:auto; display:flex; gap:14px; }
.suave { color:var(--suave); }
main { display:flex; flex-wrap:wrap; gap:20px; padding:16px; align-items:flex-start; }
.folha img { width:min(560px, 100%); border:1px solid var(--borda); display:block; }
.folha p { margin:6px 0 0; font-size:13px; }
form { flex:1; min-width:300px; max-width:720px; }
fieldset { border:1px solid var(--borda); border-radius:8px; background:var(--cartao);
  padding:10px 14px 12px; margin:0 0 12px; }
legend { font-weight:600; padding:0 4px; }
.caixas { display:flex; gap:6px; margin:4px 0 8px; }
.cx { flex:0 1 72px; min-width:0; text-align:center; font-size:12px; color:var(--suave); }
.cx img { width:100%; height:auto; display:block; border:2px solid var(--borda);
  border-radius:4px; }
.cx.baixa img { border-color:var(--destaque); }
.cx.baixa { color:var(--destaque); font-weight:600; }
input[type=text] { font:600 24px/1.2 ui-monospace, monospace; letter-spacing:0.25em;
  width:100%; padding:6px 8px; border:1px solid var(--borda); border-radius:6px;
  background:var(--campo); color:var(--texto); }
input[type=text]:focus { outline:2px solid var(--link); outline-offset:1px; }
.motivos { font-size:13px; color:var(--destaque); margin:6px 0 0; }
.erro { color:var(--erro); font-weight:600; font-size:13px; margin:6px 0 0; }
.salvo { color:var(--ok); }
.acoes { display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
button { font:600 15px system-ui, sans-serif; padding:9px 18px; border-radius:6px;
  border:0; background:var(--link); color:#fff; cursor:pointer; }
details { margin:4px 16px 20px; }
details ul { columns:3 200px; font-size:13px; padding-left:18px; }
"""


def _pagina(titulo, corpo):
    return (f'<!doctype html><html lang="pt-br"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{html.escape(titulo)}</title><style>{CSS}</style></head>'
            f'<body>{corpo}</body></html>')


def pagina_foto(base, i, valores=None, erros=None, aviso=''):
    foto = base.fotos[i]
    rot = base.rotulos()
    salvo = rot.get(foto.name)
    lido = base.leitura(i)
    esc = html.escape
    n = len(base.fotos)
    feitas = sum(p.name in rot for p in base.fotos)

    cab = (f'<header><h1>{esc(foto.name)}</h1>'
           f'<span class="suave">foto {i + 1} de {n} · {feitas} rotulada(s)</span>'
           + (' <span class="salvo">✓ já rotulada</span>' if salvo else '')
           + f'<nav class="nav"><a href="/f/{(i - 1) % n}">← anterior</a>'
           f'<a href="/f/{(i + 1) % n}">próxima →</a>'
           f'<a href="/pendente">próxima sem rótulo</a></nav></header>')

    if 'erro' in lido:
        return _pagina(foto.name, cab + f'<main><p class="erro">{esc(lido["erro"])}</p></main>')

    if lido['detectada']:
        legenda = ('Folha retificada. Caixa verde: lida com confiança; laranja: '
                   'confiança baixa; cinza: linha fora do layout.')
    else:
        legenda = 'Folha não detectada: leia os valores na foto original.'
    folha = (f'<section class="folha"><a href="/foto/{i}" target="_blank" '
             f'title="abrir a foto original"><img src="{lido["folha"]}" alt="folha"></a>'
             f'<p class="suave">{legenda} Clique para abrir a foto original.</p>'
             + (f'<p class="salvo">{esc(aviso)}</p>' if aviso else '') + '</section>')

    campos_html, foco = [], None
    for c in lido['campos']:
        nome, nc = c['nome'], c['n']
        alfa = saida.alfabeto(nome)
        if valores is not None:
            v = valores.get(nome, '')
        elif salvo:
            v = salvo.get(nome, '')
        else:
            v = c['sugestao'] if base.sugerir else ''
        tiles = []
        for k, cel in enumerate(c['celulas']):
            if not base.sugerir:
                txt = f'{k + 1}'
            elif cel['vazia']:
                txt = 'vazia'
            else:
                txt = f'{cel["rotulo"]} · {cel["confianca"]:.2f}'
            tiles.append(f'<div class="cx{" baixa" if cel["baixa"] and base.sugerir else ""}">'
                         f'<img src="{cel["img"]}" alt="caixa {k + 1}">{txt}</div>')
        if not c['celulas']:
            tiles.append('<span class="suave">nenhuma caixa encontrada; leia na folha</span>')
        problema = (erros or {}).get(nome)
        if foco is None and (problema or (not salvo and c['motivos'])):
            foco = nome
        motivos = ('<p class="motivos">' + esc('; '.join(c['motivos'])) + '</p>'
                   if c['motivos'] and base.sugerir and not salvo else '')
        campos_html.append(
            f'<fieldset><legend>{esc(nome)} <span class="suave">({nc} caixa{"s" if nc > 1 else ""})'
            f'</span></legend><div class="caixas">{"".join(tiles)}</div>'
            f'<input type="text" name="{nome}" id="{nome}" value="{esc(v)}" '
            f'pattern="[{alfa}{alfa.lower()}_]{{{nc}}}" '
            f'title="{nc} caractere(s): {_resumo(alfa)} ou _ por caixa" '
            f'autocomplete="off" spellcheck="false" '
            f'inputmode="{"numeric" if alfa == saida.DIGITOS else "text"}">'
            + motivos + (f'<p class="erro">{esc(problema)}</p>' if problema else '')
            + '</fieldset>')
    foco = foco or saida.LAYOUT[0][0]

    form = (f'<form method="post" action="/f/{i}">{"".join(campos_html)}'
            '<div class="acoes"><button type="submit">Salvar e ir para a próxima (Enter)</button>'
            '<span class="suave">Um caractere por caixa; <b>_</b> para caixa em branco.</span>'
            '</div></form>')
    lista = ''.join(f'<li><a href="/f/{k}">{esc(p.name)}</a>'
                    f'{" ✓" if p.name in rot else ""}</li>' for k, p in enumerate(base.fotos))
    script = (f'<script>const e=document.getElementById({foco!r});'
              'e.focus();e.select();'
              'document.querySelectorAll("input[type=text]").forEach('
              'x=>x.addEventListener("focus",()=>x.select()));</script>')
    return _pagina(foto.name, cab + f'<main>{folha}{form}</main>'
                   f'<details><summary>Todas as fotos</summary><ul>{lista}</ul></details>'
                   + script)


def pagina_fim(base):
    n = len(base.fotos)
    corpo = (f'<header><h1>Base rotulada</h1><span class="suave">{n} de {n} fotos com '
             f'rótulo em {html.escape(str(base.csv))}</span>'
             f'<nav class="nav"><a href="/f/0">rever a primeira</a></nav></header>'
             '<main><p>Para medir o pipeline nessa base: '
             '<code>python scripts/avaliar_base.py</code></p></main>')
    return _pagina('Base rotulada', corpo)


def criar_servidor(base, porta):
    class Tratador(BaseHTTPRequestHandler):
        def _enviar(self, corpo, tipo='text/html; charset=utf-8', codigo=200):
            dados = corpo.encode() if isinstance(corpo, str) else corpo
            self.send_response(codigo)
            self.send_header('Content-Type', tipo)
            self.send_header('Content-Length', str(len(dados)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(dados)

        def _ir(self, destino):
            self.send_response(303)
            self.send_header('Location', destino)
            self.end_headers()

        def _indice(self, prefixo):
            try:
                i = int(self.path[len(prefixo):])
            except ValueError:
                return None
            return i if 0 <= i < len(base.fotos) else None

        def do_GET(self):
            if self.path in ('/', '/pendente'):
                i = base.proxima_pendente()
                return self._ir(f'/f/{i}' if i is not None else '/fim')
            if self.path == '/fim':
                return self._enviar(pagina_fim(base))
            if self.path.startswith('/f/') and (i := self._indice('/f/')) is not None:
                return self._enviar(pagina_foto(base, i))
            if self.path.startswith('/foto/') and (i := self._indice('/foto/')) is not None:
                p = base.fotos[i]
                return self._enviar(p.read_bytes(), TIPOS[p.suffix.lower()])
            self._enviar('não encontrado', 'text/plain; charset=utf-8', 404)

        def do_POST(self):
            if not self.path.startswith('/f/') or (i := self._indice('/f/')) is None:
                return self._enviar('não encontrado', 'text/plain; charset=utf-8', 404)
            tam = int(self.headers.get('Content-Length', 0))
            dados = parse_qs(self.rfile.read(tam).decode(), keep_blank_values=True)
            valores = {nome: dados.get(nome, [''])[0].strip().upper()
                       for nome, _ in saida.LAYOUT}
            erros = base.validar(valores)
            if erros:
                return self._enviar(pagina_foto(base, i, valores, erros))
            base.salvar(i, valores)
            prox = base.proxima_pendente(i)
            self._ir(f'/f/{prox}' if prox is not None else '/fim')

        def log_message(self, *args):
            pass

    return HTTPServer(('127.0.0.1', porta), Tratador)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--fotos', default=str(RAIZ / 'data' / 'brutas'))
    ap.add_argument('--rotulos', default=str(RAIZ / 'data' / 'rotulos' / 'rotulos.csv'))
    ap.add_argument('--classificador', default='cnn', choices=['cnn', 'mlp', 'template'])
    ap.add_argument('--sem-sugestao', action='store_true',
                    help='campos em branco, sem mostrar a leitura do classificador')
    ap.add_argument('--porta', type=int, default=8765)
    ap.add_argument('--sem-navegador', action='store_true',
                    help='nao abre o navegador automaticamente')
    args = ap.parse_args()

    base = Base(args.fotos, args.rotulos, classificacao.carregar(args.classificador),
                sugerir=not args.sem_sugestao)
    if not base.fotos:
        sys.exit(f'nenhuma foto (.jpg, .jpeg, .png) em {args.fotos}')
    feitas = sum(p.name in base.rotulos() for p in base.fotos)
    servidor = criar_servidor(base, args.porta)
    url = f'http://127.0.0.1:{args.porta}/'
    print(f'{len(base.fotos)} fotos, {feitas} ja rotuladas; rotulos em {args.rotulos}')
    print(f'abra {url}  (Ctrl+C para sair)', flush=True)
    if not args.sem_navegador:
        webbrowser.open(url)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print('\nencerrado')


if __name__ == '__main__':
    main()
