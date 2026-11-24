"""Encadeia as etapas implementadas ate aqui (1 a 7)."""

from . import binarizacao, folha, grade, preprocessamento, segmentacao


def processar(img_bgr, metodo_bin='gauss', classificador=None):
    """Devolve um dicionario com o resultado de cada etapa.

    A etapa 7 so roda se `classificador` for dado (ver
    `classificacao.carregar`); ela preenche 'rotulo' e 'confianca' em cada
    celula de 'caracteres'.
    """
    prep = preprocessamento.preparar(img_bgr)
    vertices = folha.detectar_folha(prep)
    if vertices is None:
        return {'prep': prep, 'vertices': None}

    reta, H = folha.retificar(img_bgr, vertices)
    binaria = binarizacao.METODOS[metodo_bin](preprocessamento.cinza(reta))
    g = grade.localizar(binaria)
    caracteres = segmentacao.segmentar(binaria, g['celulas'])
    if classificador is not None:
        from . import classificacao          # importa o PyTorch so se preciso
        classificacao.classificar(caracteres, classificador)
    return {'prep': prep, 'vertices': vertices, 'H': H,
            'retificada': reta, 'binaria': binaria,
            'grade': g, 'celulas': g['celulas'],
            'caracteres': caracteres}
