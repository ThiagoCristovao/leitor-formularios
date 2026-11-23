"""Encadeia as etapas implementadas ate aqui (1 a 6)."""

from . import binarizacao, folha, grade, preprocessamento, segmentacao


def processar(img_bgr, metodo_bin='gauss'):
    """Devolve um dicionario com o resultado de cada etapa."""
    prep = preprocessamento.preparar(img_bgr)
    vertices = folha.detectar_folha(prep)
    if vertices is None:
        return {'prep': prep, 'vertices': None}

    reta, H = folha.retificar(img_bgr, vertices)
    binaria = binarizacao.METODOS[metodo_bin](preprocessamento.cinza(reta))
    g = grade.localizar(binaria)
    return {'prep': prep, 'vertices': vertices, 'H': H,
            'retificada': reta, 'binaria': binaria,
            'grade': g, 'celulas': g['celulas'],
            'caracteres': segmentacao.segmentar(binaria, g['celulas'])}
