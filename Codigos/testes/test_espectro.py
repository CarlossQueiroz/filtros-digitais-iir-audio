"""Testes da análise espectral com sinais sintéticos de propriedades conhecidas."""

import numpy as np
import pytest

from pds import espectro


def test_calibracao_amplitude_fft_senoide_centrada():
    # Senoide de amplitude 0,3 em bin exato -> amplitude estimada = 0,3
    fs, n = 48000, 48000
    f0, a = 1000.0, 0.3
    x = a * np.sin(2 * np.pi * f0 * np.arange(n) / fs)
    f, amp = espectro.espectro_amplitude_fft(x, fs)
    k = np.argmin(np.abs(f - f0))
    assert f[1] - f[0] == pytest.approx(fs / n)
    assert amp[k] == pytest.approx(a, rel=1e-9)


def test_calibracao_amplitude_welch():
    fs, nperseg = 48000, 4800
    f0, a = 1000.0, 0.25  # f0 * nperseg / fs = 100 -> bin exato
    x = a * np.sin(2 * np.pi * f0 * np.arange(10 * fs) / fs)
    f, amp = espectro.amplitude_welch(x, fs, nperseg)
    assert amp[np.argmin(np.abs(f - f0))] == pytest.approx(a, rel=1e-6)


def test_dep_welch_respeita_parseval():
    # Integral da DEP = variância do ruído branco
    rng = np.random.default_rng(1)
    sigma = 0.05
    x = rng.normal(0, sigma, 2**18)
    f, p = espectro.dep_welch(x, 48000, 4096)
    assert espectro.energia_faixa(f, p, 0, 24001) == pytest.approx(sigma**2, rel=0.02)


def test_graus_liberdade_sem_sobreposicao_e_2K():
    n, l = 10 * 1024, 1024
    nu = espectro.graus_liberdade_welch(n, l, sobreposicao=0.0)
    assert nu == pytest.approx(2 * 10)


def test_graus_liberdade_hann_50_por_cento():
    # Hann com 50 %: rho(1) = 1/6 -> nu = 2K / (1 + 2 (1 - 1/K) / 36)
    n, l = 2**16, 1024
    k = espectro.numero_segmentos_welch(n, l, 0.5)
    esperado = 2 * k / (1 + 2 * (1 - 1 / k) * (1 / 6) ** 2)
    assert espectro.graus_liberdade_welch(n, l, 0.5) == pytest.approx(esperado, rel=1e-3)


def test_intervalo_confianca_cobre_valor_verdadeiro():
    inf, sup = espectro.intervalo_confianca_dep(100, 0.95)
    assert inf < 1 < sup


def test_nota_mais_proxima_e_frequencia_nota():
    assert espectro.nota_mais_proxima(440.0)["nota"] == "A4"
    assert espectro.nota_mais_proxima(440.0)["desvio_cents"] == pytest.approx(0.0)
    assert espectro.frequencia_nota("A4") == pytest.approx(440.0)
    assert espectro.frequencia_nota("C4") == pytest.approx(261.6256, abs=1e-3)
    assert espectro.frequencia_nota("D1") == pytest.approx(36.7081, abs=1e-3)
    assert espectro.frequencia_nota("Bb7") == pytest.approx(3729.310, abs=1e-2)
    # meio semitom acima de A4 -> +50 cents (ou -50 da nota seguinte)
    d = espectro.nota_mais_proxima(440 * 2 ** (0.49 / 12))
    assert d["nota"] == "A4" and d["desvio_cents"] == pytest.approx(49.0)


def test_relacoes_harmonicas():
    freqs = np.array([100.0, 201.0, 302.0, 330.0, 1170.0])
    rel = espectro.relacoes_harmonicas(freqs, tolerancia_rel=0.015, n_max=10)
    assert rel[0] == []
    assert rel[1] == [(2, 100.0)]
    assert (3, 100.0) in rel[2]
    assert rel[3] == []  # 330/100 = 3,3: desvio de 10 % de 3 x 100, fora da tolerância
    assert rel[4] == []  # 1170/100 = 11,7 -> n=12 > n_max e fora da tolerância


def test_energia_acumulada():
    f = np.arange(0, 100.0)
    dep = np.zeros_like(f)
    dep[10] = 1.0
    dep[50] = 1.0
    r = espectro.frequencias_energia_acumulada(f, dep, [0.5, 0.99])
    assert r[0.5] == 10.0 and r[0.99] == 50.0


def test_faixas_oitava_contiguas():
    faixas = espectro.faixas_oitava(20, 24000)
    for (a, _, b), (c, _, _) in zip(faixas, faixas[1:]):
        assert b == pytest.approx(c)
    assert any(fc == 1000.0 for _, fc, _ in faixas)
