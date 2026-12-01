"""Testes da leitura de áudio e da proteção dos originais (Fase 1)."""

import json

import numpy as np
import pytest
from scipy.io import wavfile

from pds import config, io_audio


# ---------------------------------------------------------------------------
# Integridade dos arquivos originais reais
# ---------------------------------------------------------------------------
def test_registro_de_integridade_cobre_os_dois_sinais():
    registro = json.loads(config.ARQUIVO_INTEGRIDADE.read_text(encoding="utf-8"))
    nomes = {d["arquivo"] for d in config.SINAIS.values()}
    assert set(registro["arquivos"]) == nomes


def test_originais_inalterados():
    # Lança ErroIntegridade se algum SHA-256 divergir do registrado
    conferidos = io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    assert len(conferidos) == 2


# ---------------------------------------------------------------------------
# Leitura por duas vias com um WAV sintético de propriedades conhecidas
# ---------------------------------------------------------------------------
@pytest.fixture
def wav_sintetico(tmp_path):
    fs = 8000
    x = np.array([0, 16384, -16384, 32767, -32768, 1, -1, 0, 123], dtype=np.int16)
    caminho = tmp_path / "teste.wav"
    wavfile.write(caminho, fs, x)
    return caminho, fs, x


def test_cabecalho_manual_de_wav_sintetico(wav_sintetico):
    caminho, fs, x = wav_sintetico
    cab = io_audio.ler_cabecalho_wav(caminho)
    assert cab["codigo_formato"] == 1
    assert cab["fs_hz"] == fs
    assert cab["canais"] == 1
    assert cab["bits_por_amostra"] == 16
    assert cab["amostras_por_canal"] == x.size
    assert cab["tamanho_dados_bytes"] == 2 * x.size


def test_leitura_scipy_preserva_amostras(wav_sintetico):
    caminho, fs, x = wav_sintetico
    fs_lido, x_lido = io_audio.ler_wav(caminho)
    assert fs_lido == fs
    assert x_lido.dtype == np.int16
    np.testing.assert_array_equal(x_lido, x)


def test_normalizacao_int16():
    x = np.array([-32768, -16384, 0, 16384, 32767], dtype=np.int16)
    esperado = np.array([-1.0, -0.5, 0.0, 0.5, 32767 / 32768])
    np.testing.assert_array_equal(io_audio.para_ponto_flutuante(x), esperado)


@pytest.mark.parametrize("chave", list(config.SINAIS))
def test_cabecalho_e_scipy_concordam_nos_originais(chave):
    caminho = config.caminho_original(chave)
    cab = io_audio.ler_cabecalho_wav(caminho)
    fs, x = io_audio.ler_wav(caminho)
    assert cab["fs_hz"] == fs
    assert cab["amostras_por_canal"] == x.shape[0]
    assert cab["bits_por_amostra"] == x.dtype.itemsize * 8


# ---------------------------------------------------------------------------
# Proteção contra gravação e contra sobrescrita do registro
# ---------------------------------------------------------------------------
def test_gravacao_proibida_na_pasta_dos_originais():
    with pytest.raises(io_audio.ErroGravacaoProibida):
        io_audio.garantir_caminho_gravacao(config.DIR_AUDIO_ORIGINAIS / "qualquer.wav")
    with pytest.raises(io_audio.ErroGravacaoProibida):
        io_audio.garantir_caminho_gravacao(config.DIR_AUDIO_ORIGINAIS)


def test_gravacao_permitida_fora_dos_originais(tmp_path):
    destino = tmp_path / "saida.csv"
    assert io_audio.garantir_caminho_gravacao(destino) == destino.resolve()


def test_registro_nao_e_sobrescrito(tmp_path, wav_sintetico):
    caminho, _, _ = wav_sintetico
    destino = tmp_path / "registro.json"
    destino.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        io_audio.registrar_integridade([caminho], destino)


def test_modificacao_e_detectada(tmp_path):
    # Arquivo e registro sintéticos numa raiz temporária
    arquivo = tmp_path / "a.bin"
    arquivo.write_bytes(b"conteudo original")
    registro = {
        "arquivos": {
            "a.bin": {
                "caminho_relativo": "a.bin",
                "sha256": io_audio.calcular_sha256(arquivo),
            }
        }
    }
    reg_json = tmp_path / "reg.json"
    reg_json.write_text(json.dumps(registro), encoding="utf-8")
    assert io_audio.verificar_integridade(reg_json, raiz=tmp_path)  # íntegro
    arquivo.write_bytes(b"conteudo alterado")
    with pytest.raises(io_audio.ErroIntegridade):
        io_audio.verificar_integridade(reg_json, raiz=tmp_path)


# ------------------------------------------------------------- Fase 6: gravação
def test_quantizar_pcm16_erro_de_meio_lsb():
    rng = np.random.default_rng(5)
    x = rng.uniform(-0.9, 0.9, 10000)
    q, info = io_audio.quantizar_pcm16(x)
    assert q.dtype == np.int16
    assert info["erro_max_lsb"] <= 0.5 + 1e-9
    assert info["amostras_no_extremo"] == 0


def test_quantizar_pcm16_recusa_saturacao():
    with pytest.raises(io_audio.ErroSaturacao):
        io_audio.quantizar_pcm16(np.array([0.0, 1.0001]))


def test_escrever_e_reler_wav_e_exato(tmp_path):
    fs = 48000
    q_ref = np.array([-32768, -1, 0, 1, 12345, 32767], dtype=np.int16)
    x = q_ref.astype(np.float64) / 32768.0          # valores exatamente representáveis
    caminho = tmp_path / "teste.wav"
    info = io_audio.escrever_wav_pcm16(caminho, x, fs)
    fs_lido, q = io_audio.ler_wav(caminho)
    cab = io_audio.ler_cabecalho_wav(caminho)
    assert fs_lido == fs and np.array_equal(q, q_ref)
    assert (cab["canais"], cab["bits_por_amostra"], cab["amostras_por_canal"]) == (1, 16, len(x))
    assert info["sha256"] == io_audio.calcular_sha256(caminho)


def test_escrever_wav_recusa_pasta_dos_originais():
    with pytest.raises(io_audio.ErroGravacaoProibida):
        io_audio.escrever_wav_pcm16(config.DIR_AUDIO_ORIGINAIS / "nao_deve_existir.wav", np.zeros(10), 48000)
    assert not (config.DIR_AUDIO_ORIGINAIS / "nao_deve_existir.wav").exists()
