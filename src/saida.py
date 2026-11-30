"""Etapa 8 - saida estruturada e metricas.

`estruturar` transforma o resultado do pipeline num dicionario por campo do
formulario (serializavel em JSON), com o valor lido, a confianca de cada
digito e uma marcacao de revisao quando algo nao bate:

- o campo nao foi encontrado, ou tem um numero de caixas diferente do layout;
- algum digito tem confianca abaixo do limiar do classificador;
- ha caixa em branco entre digitos (ex.: "23_8");
- o campo inteiro esta em branco (num cadastro, quase sempre um digito que
  as etapas 5 e 6 perderam).

`comparar` e `agregar` medem a leitura contra os rotulos: acerto por campo,
taxa de erro por caractere (CER, distancia de edicao), acerto por caixa e, o
que mais importa num sistema que aceita leituras sem conferencia, quantos
campos errados passaram sem marcacao de revisao.

Formato dos rotulos: uma string por campo, um caractere por caixa, com "_"
para caixa em branco ("23_8072"). So os digitos ("238072") tambem servem; nesse
caso nao ha metrica por caixa para o campo.
"""

import csv
from pathlib import Path

import numpy as np

# Campos do formulario, de cima para baixo, com o numero de caixas de cada um.
LAYOUT = (('MATRICULA', 7), ('IDADE', 2), ('TURMA', 1), ('NOTA', 2))

DIGITOS = '0123456789'
LETRAS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'

# Caracteres aceitos em cada campo; campo ausente daqui aceita DIGITOS.
# A TURMA e uma letra, lida pelo classificador de letras (EMNIST). Para
# aceitar so as turmas que existem, restrinja o alfabeto (ex.: 'AB'): a
# leitura passa a escolher a mais provavel entre elas.
ALFABETOS = {'TURMA': LETRAS}

# A base sintetica (gerar_sintetico.py) poe digitos em todos os campos.
ALFABETOS_SINTETICO = {}


def alfabeto(nome, alfabetos=None):
    """Caracteres aceitos no campo `nome`."""
    return (ALFABETOS if alfabetos is None else alfabetos).get(nome, DIGITOS)

# Confianca minima para aceitar um digito sem revisao, por classificador.
# Meta: >= 99,5% de acerto nos campos aceitos. Medido por
# scripts/avaliar_base.py em duas bases sinteticas de 300 folhas manuscritas,
# uma de calibracao (sementes 1000-1299) e outra de teste (5000-5299). Para a
# CNN, 0.95 atingia a meta na calibracao mas nao no teste; 0.97 atinge nas
# duas. Ver README. Recalibrar com a base real.
LIMIARES = {'CNN': 0.97, 'MLP': 0.98, 'Template': 0.91}
LIMIAR_PADRAO = 0.97
BRANCO = '_'


# ---------------------------------------------------------------- linhas -> campos

def associar_linhas(n_por_linha, layout=LAYOUT):
    """Associa linhas detectadas a campos do layout, preservando a ordem.

    Alinhamento por programacao dinamica, como na distancia de edicao: casar
    a linha i com o campo j custa a diferenca no numero de caixas; pular uma
    linha (espuria) ou um campo (nao encontrado) custa o seu numero de caixas.
    Devolve, para cada campo, o indice da linha ou None.
    """
    esperadas = [n for _, n in layout]
    L, C = len(n_por_linha), len(esperadas)
    custo = np.zeros((L + 1, C + 1))
    custo[1:, 0] = np.cumsum(n_por_linha)
    custo[0, 1:] = np.cumsum(esperadas)
    for i in range(1, L + 1):
        for j in range(1, C + 1):
            custo[i, j] = min(custo[i - 1, j - 1] + abs(n_por_linha[i - 1] - esperadas[j - 1]),
                              custo[i - 1, j] + n_por_linha[i - 1],
                              custo[i, j - 1] + esperadas[j - 1])
    campo_linha = [None] * C
    i, j = L, C
    while i > 0 and j > 0:
        casar = custo[i - 1, j - 1] + abs(n_por_linha[i - 1] - esperadas[j - 1])
        if custo[i, j] == casar:
            campo_linha[j - 1] = i - 1
            i, j = i - 1, j - 1
        elif custo[i, j] == custo[i - 1, j] + n_por_linha[i - 1]:
            i -= 1
        else:
            j -= 1
    return campo_linha


# ---------------------------------------------------------------- saida

def estruturar(resultado, layout=LAYOUT, limiar=None, classificador=None):
    """Monta a saida estruturada a partir de `pipeline.processar`.

    `limiar` padrao: LIMIARES[classificador.nome] (ou LIMIAR_PADRAO).
    """
    if limiar is None:
        nome = getattr(classificador, 'nome', 'CNN')
        limiar = LIMIARES.get(nome, LIMIAR_PADRAO)

    if resultado.get('vertices') is None:
        campos = {nome: {'valor': None, 'caixas': None, 'confianca': None,
                         'digitos': [], 'revisar': True,
                         'motivos': ['folha nao detectada']}
                  for nome, _ in layout}
        return {'folha_detectada': False, 'revisar': True, 'campos': campos}

    linhas = resultado['caracteres']
    campo_linha = associar_linhas([len(l) for l in linhas], layout)
    campos = {}
    for (nome, n_esp), k in zip(layout, campo_linha):
        if k is None:
            campos[nome] = {'valor': None, 'caixas': None, 'confianca': None,
                            'digitos': [], 'revisar': True,
                            'motivos': ['campo nao encontrado']}
            continue

        celulas = linhas[k]
        motivos = []
        if len(celulas) != n_esp:
            motivos.append(f'{len(celulas)} caixas detectadas, {n_esp} esperadas')

        digitos, caixas = [], ''
        for i, c in enumerate(celulas):
            if c['vazia']:
                digitos.append(None)
                caixas += BRANCO
                continue
            if c.get('rotulo') is None:
                raise ValueError('pipeline rodou sem classificador (etapa 7)')
            digitos.append({'rotulo': c['rotulo'],          # int ou letra
                            'confianca': round(float(c['confianca']), 4),
                            'caixa': [int(v) for v in c['caixa']]})
            caixas += str(c['rotulo'])
            if c['confianca'] < limiar:
                motivos.append(f'confianca {c["confianca"]:.2f} na caixa {i + 1}')

        if BRANCO in caixas.strip(BRANCO):
            motivos.append('caixa em branco entre digitos')
        if not caixas.strip(BRANCO):
            motivos.append('campo em branco')
        confs = [d['confianca'] for d in digitos if d]
        campos[nome] = {'valor': caixas.replace(BRANCO, ''),
                        'caixas': caixas,
                        'confianca': min(confs) if confs else None,
                        'digitos': digitos,
                        'revisar': bool(motivos),
                        'motivos': motivos}
    return {'folha_detectada': True,
            'revisar': any(c['revisar'] for c in campos.values()),
            'campos': campos}


# ---------------------------------------------------------------- metricas

def distancia_edicao(a, b):
    """Distancia de Levenshtein entre duas strings."""
    ant = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        atual = [i]
        for j, cb in enumerate(b, 1):
            atual.append(min(ant[j] + 1, atual[j - 1] + 1, ant[j - 1] + (ca != cb)))
        ant = atual
    return ant[-1]


def comparar(saida, rotulos, layout=LAYOUT):
    """Compara a saida de uma folha com os rotulos dela, campo a campo."""
    res = []
    for nome, n_esp in layout:
        verdade = rotulos.get(nome)
        if verdade is None:
            continue
        verdade = verdade.strip()
        valor_v = verdade.replace(BRANCO, '')
        c = saida['campos'][nome]
        lido = c['valor'] or ''
        r = {'campo': nome, 'verdade': valor_v, 'lido': c['valor'],
             'certo': c['valor'] == valor_v,
             'dist': distancia_edicao(lido, valor_v), 'n_car': len(valor_v),
             'revisar': c['revisar'], 'confianca': c['confianca'],
             'outros_motivos': any(not m.startswith('confianca')
                                   for m in c['motivos']),
             'caixas_certas': None, 'n_caixas': None}
        if len(verdade) == n_esp and c['caixas'] and len(c['caixas']) == n_esp:
            r['caixas_certas'] = sum(a == b for a, b in zip(c['caixas'], verdade))
            r['n_caixas'] = n_esp
        elif len(verdade) == n_esp:
            r['caixas_certas'], r['n_caixas'] = 0, n_esp
        res.append(r)
    return res


def agregar(comparacoes):
    """Resume uma lista de resultados de `comparar` (todas as folhas)."""
    cs = [c for folha in comparacoes for c in folha]
    if not cs:
        return {}
    n = len(cs)
    certos = sum(c['certo'] for c in cs)
    aceitos = [c for c in cs if not c['revisar']]
    caixas = [c for c in cs if c['n_caixas']]
    return {
        'campos': n,
        'acuracia_campo': certos / n,
        'cer': sum(c['dist'] for c in cs) / max(1, sum(c['n_car'] for c in cs)),
        'acuracia_caixa': (sum(c['caixas_certas'] for c in caixas)
                           / sum(c['n_caixas'] for c in caixas)) if caixas else None,
        'revisar': 1 - len(aceitos) / n,
        'acuracia_aceitos': (sum(c['certo'] for c in aceitos) / len(aceitos)
                             if aceitos else None),
        'erros_nao_sinalizados': sum(not c['certo'] for c in aceitos) / n,
        'erros_pegos_na_revisao': (sum(not c['certo'] and c['revisar'] for c in cs)
                                   / max(1, n - certos)),
    }


def curva_cobertura(comparacoes, limiares):
    """Para cada limiar de confianca: fracao de campos aceitos e acuracia deles.

    Considera so a confianca (um campo com outro motivo de revisao continua
    fora). Serve para escolher o limiar.
    """
    cs = [c for folha in comparacoes for c in folha]
    pts = []
    for t in limiares:
        aceitos = [c for c in cs
                   if c['confianca'] is not None and c['confianca'] >= t
                   and not c['outros_motivos']]
        pts.append((t, len(aceitos) / len(cs),
                    np.mean([c['certo'] for c in aceitos]) if aceitos else np.nan))
    return pts


# ---------------------------------------------------------------- rotulos

def ler_rotulos(caminho):
    """Le rotulos.csv: coluna `arquivo` mais uma coluna por campo (texto)."""
    with open(caminho, newline='', encoding='utf-8') as f:
        return {linha['arquivo']: {k: v for k, v in linha.items() if k != 'arquivo'}
                for linha in csv.DictReader(f)}


def escrever_rotulos(caminho, rotulos, layout=LAYOUT):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['arquivo'] + [n for n, _ in layout],
                           lineterminator='\n')
        w.writeheader()
        for arquivo, campos in rotulos.items():
            w.writerow({'arquivo': arquivo, **campos})
