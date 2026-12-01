"""Testes das estatísticas de caracterização com sinais de valor analítico conhecido."""

import numpy as np
import pytest

from pds import caracterizacao


def test_senoide_rms_e_fator_de_crista():
    # Senoide de amplitude A com número inteiro de períodos:
    # RMS = A/sqrt(2); fator de crista = sqrt(2) = 3,0103 dB
    fs, f0, a = 48000, 1000, 0.5
    n = np.arange(fs)  # 1 s -> 1000 períodos completos
    x = a * np.sin(2 * np.pi * f0 * n / fs)
    est = caracterizacao.estatisticas_tempo(x, fs)
    assert est["rms"] == pytest.approx(a / np.sqrt(2), rel=1e-9)
    assert est["pico"] == pytest.approx(a, rel=1e-9)
    assert est["fator_crista_db"] == pytest.approx(20 * np.log10(np.sqrt(2)), abs=1e-6)
    assert est["nivel_dc"] == pytest.approx(0.0, abs=1e-12)
    assert est["duracao_s"] == pytest.approx(1.0)


def test_nivel_dc_e_rms_ac():
    # x = DC + senoide: média = DC; RMS_AC = A/sqrt(2); RMS^2 = DC^2 + A^2/2
    fs, dc, a = 1000, 0.1, 0.2
    n = np.arange(fs)
    x = dc + a * np.sin(2 * np.pi * 10 * n / fs)
    est = caracterizacao.estatisticas_tempo(x, fs)
    assert est["nivel_dc"] == pytest.approx(dc, rel=1e-9)
    assert est["rms_ac"] == pytest.approx(a / np.sqrt(2), rel=1e-9)
    assert est["rms"] ** 2 == pytest.approx(dc**2 + a**2 / 2, rel=1e-9)


def test_sequencias_nulas_no_inicio_e_no_fim():
    x = np.array([0.0, 0.0, 0.0, 0.3, 0.0, -0.2, 0.0, 0.0])
    est = caracterizacao.estatisticas_tempo(x, 8)
    assert est["nulas_no_inicio"] == 3
    assert est["nulas_no_fim"] == 2
    assert est["amostras_nulas"] == 6


def test_dbfs():
    assert caracterizacao.db20(1.0) == pytest.approx(0.0)
    assert caracterizacao.db20(0.5) == pytest.approx(-6.0206, abs=1e-4)
    assert caracterizacao.db20(0.0) == float("-inf")


def test_contagem_de_extremos_int16():
    x = np.array([-32768, -32768, 0, 32767, 5], dtype=np.int16)
    ext = caracterizacao.contar_extremos_inteiros(x)
    assert ext["no_minimo"] == 2
    assert ext["no_maximo"] == 1
