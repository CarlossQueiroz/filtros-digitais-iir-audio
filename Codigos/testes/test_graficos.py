"""Testes do estilo gráfico: vírgula decimal e bloqueio de gravação."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from pds import config, graficos, io_audio  # noqa: E402


def test_rotulos_dos_eixos_usam_virgula(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0.0, 2.5], [-0.75, 0.75])
    graficos.salvar_figura(fig, "teste", destino=tmp_path)
    fig.canvas.draw()  # força o cálculo dos rótulos
    rotulos = [t.get_text() for t in ax.get_xticklabels() + ax.get_yticklabels()]
    textos = [r for r in rotulos if r]
    assert textos, "nenhum rótulo gerado"
    assert all("." not in r for r in textos)
    assert any("," in r for r in textos)


def test_figura_nao_pode_ser_salva_nos_originais():
    fig, _ = plt.subplots()
    with pytest.raises(io_audio.ErroGravacaoProibida):
        graficos.salvar_figura(fig, "proibida", destino=config.DIR_AUDIO_ORIGINAIS)
    plt.close(fig)
