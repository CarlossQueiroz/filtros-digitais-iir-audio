"""Leitura de áudio e proteção da integridade dos arquivos originais.

Responsabilidades (Fase 1):
  * calcular, registrar e verificar o SHA-256 dos arquivos originais;
  * ler o cabeçalho RIFF/WAVE "à mão" (biblioteca padrão), como via
    independente de conferência;
  * ler as amostras com scipy.io.wavfile;
  * converter amostras inteiras para ponto flutuante normalizado;
  * impedir qualquer gravação dentro de audio/originais/.

Fase 6: quantização para PCM de 16 bits e gravação de WAV, sempre fora de
audio/originais/ (garantir_caminho_gravacao).
"""

from __future__ import annotations

import hashlib
import json
import struct
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from . import config


class ErroIntegridade(RuntimeError):
    """Um arquivo original está ausente ou foi modificado."""


class ErroGravacaoProibida(PermissionError):
    """Tentativa de gravar dentro da pasta dos áudios originais."""


# ---------------------------------------------------------------------------
# Proteção contra gravação na pasta dos originais
# ---------------------------------------------------------------------------
def garantir_caminho_gravacao(caminho: Path | str) -> Path:
    """Devolve o caminho se for permitido gravar nele; caso contrário, lança erro.

    Todas as funções do projeto que gravam arquivos chamam esta verificação
    antes de abrir o arquivo para escrita.
    """
    caminho = Path(caminho).resolve()
    protegido = config.DIR_AUDIO_ORIGINAIS.resolve()
    if caminho == protegido or protegido in caminho.parents:
        raise ErroGravacaoProibida(
            f"Gravação proibida dentro de {protegido}: {caminho}"
        )
    return caminho


# ---------------------------------------------------------------------------
# Integridade (SHA-256)
# ---------------------------------------------------------------------------
def calcular_sha256(caminho: Path | str, tamanho_bloco: int = 1 << 20) -> str:
    """SHA-256 do arquivo, lido em blocos e em modo somente leitura ('rb')."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(tamanho_bloco), b""):
            h.update(bloco)
    return h.hexdigest()


def registrar_integridade(caminhos: list[Path], destino: Path) -> dict:
    """Grava o registro de integridade (SHA-256, tamanho, data) em JSON.

    Recusa sobrescrever um registro existente: sobrescrever poderia
    "legitimar" um arquivo modificado por engano.
    """
    destino = garantir_caminho_gravacao(destino)
    if destino.exists():
        raise FileExistsError(
            f"Registro de integridade já existe e não será sobrescrito: {destino}"
        )
    registro = {
        "algoritmo": "SHA-256",
        "registrado_em": datetime.now().isoformat(timespec="seconds"),
        "arquivos": {},
    }
    for caminho in caminhos:
        caminho = Path(caminho)
        info = caminho.stat()
        registro["arquivos"][caminho.name] = {
            "caminho_relativo": caminho.resolve().relative_to(config.RAIZ).as_posix(),
            "sha256": calcular_sha256(caminho),
            "tamanho_bytes": info.st_size,
            "modificado_em": datetime.fromtimestamp(info.st_mtime).isoformat(
                timespec="seconds"
            ),
        }
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8")
    return registro


def verificar_integridade(registro_json: Path, raiz: Path | None = None) -> dict:
    """Confere o SHA-256 atual de cada arquivo registrado.

    Lança ErroIntegridade se algum arquivo estiver ausente ou divergente.
    Devolve {nome: sha256} quando tudo confere.
    """
    raiz = Path(raiz) if raiz is not None else config.RAIZ
    registro_json = Path(registro_json)
    if not registro_json.exists():
        raise ErroIntegridade(
            f"Registro de integridade inexistente: {registro_json}. "
            "Execute codigo/etapas/e0_registrar_integridade.py primeiro."
        )
    registro = json.loads(registro_json.read_text(encoding="utf-8"))
    conferidos = {}
    for nome, dados in registro["arquivos"].items():
        caminho = raiz / dados["caminho_relativo"]
        if not caminho.exists():
            raise ErroIntegridade(f"Arquivo original ausente: {caminho}")
        atual = calcular_sha256(caminho)
        if atual != dados["sha256"]:
            raise ErroIntegridade(
                f"SHA-256 divergente em {nome}: registrado {dados['sha256']}, atual {atual}"
            )
        conferidos[nome] = atual
    return conferidos


# ---------------------------------------------------------------------------
# Leitura do cabeçalho RIFF/WAVE (via independente, sem scipy)
# ---------------------------------------------------------------------------
def ler_cabecalho_wav(caminho: Path | str) -> dict:
    """Lê os blocos ('chunks') do arquivo WAV com a biblioteca padrão.

    Estrutura de um WAV PCM:
      'RIFF' <tamanho> 'WAVE'
      'fmt ' <16+ bytes>: formato, canais, fs, taxa de bytes, alinhamento, bits
      'data' <tamanho>  : amostras intercaladas por canal
    Blocos de tamanho ímpar recebem 1 byte de preenchimento.
    Só o cabeçalho de cada bloco é lido; as amostras não são carregadas.
    """
    caminho = Path(caminho)
    blocos = []
    fmt = None
    tamanho_dados = None
    with open(caminho, "rb") as f:
        riff, tamanho_riff, wave_id = struct.unpack("<4sI4s", f.read(12))
        if riff != b"RIFF" or wave_id != b"WAVE":
            raise ValueError(f"{caminho.name} não é um arquivo RIFF/WAVE")
        while True:
            cab = f.read(8)
            if len(cab) < 8:
                break
            ident, tamanho = struct.unpack("<4sI", cab)
            blocos.append({"id": ident.decode("ascii", "replace"), "tamanho": tamanho})
            if ident == b"fmt ":
                conteudo = f.read(tamanho)
                codigo, canais, fs, taxa_bytes, alinhamento, bits = struct.unpack(
                    "<HHIIHH", conteudo[:16]
                )
                fmt = {
                    "codigo_formato": codigo,  # 1 = PCM inteiro; 3 = ponto flutuante
                    "canais": canais,
                    "fs_hz": fs,
                    "taxa_bytes_s": taxa_bytes,
                    "alinhamento_bloco": alinhamento,  # bytes por amostra (todos os canais)
                    "bits_por_amostra": bits,
                }
                if tamanho & 1:
                    f.seek(1, 1)
            else:
                if ident == b"data":
                    tamanho_dados = tamanho
                f.seek(tamanho + (tamanho & 1), 1)
    if fmt is None or tamanho_dados is None:
        raise ValueError(f"{caminho.name}: blocos 'fmt ' ou 'data' ausentes")
    return {
        "arquivo": caminho.name,
        "tamanho_arquivo_bytes": caminho.stat().st_size,
        "tamanho_riff": tamanho_riff,
        "blocos": blocos,
        **fmt,
        "tamanho_dados_bytes": tamanho_dados,
        # Nº de amostras por canal = bytes de dados / bytes por quadro
        "amostras_por_canal": tamanho_dados // fmt["alinhamento_bloco"],
    }


# ---------------------------------------------------------------------------
# Leitura das amostras
# ---------------------------------------------------------------------------
def ler_wav(caminho: Path | str) -> tuple[int, np.ndarray]:
    """Lê fs e as amostras com scipy.io.wavfile (arquivo aberto só para leitura).

    Retorna (fs, x) com x no tipo nativo do arquivo (ex.: int16). Para sinais
    mono, x tem forma (N,); para multicanal, (N, canais). mmap=False garante
    que o array seja uma cópia em memória, desvinculada do arquivo.
    """
    fs, x = wavfile.read(caminho, mmap=False)
    return int(fs), np.array(x, copy=True)


def para_ponto_flutuante(x: np.ndarray) -> np.ndarray:
    """Converte amostras para float64 normalizado em fundo de escala.

    Para PCM inteiro de B bits com sinal, a escala é 2^(B-1):
        x_norm[n] = x[n] / 2^(B-1)  ->  intervalo [-1, 1 - 2^-(B-1)]
    Ex.: int16 -> divide por 32768; -32768 vira -1,0 e 32767 vira 0,99997.
    PCM de 8 bits é sem sinal (centro em 128). Ponto flutuante é mantido.
    A conversão ocorre apenas em memória; nada é gravado de volta.
    """
    if np.issubdtype(x.dtype, np.floating):
        return x.astype(np.float64)
    if x.dtype == np.uint8:
        return (x.astype(np.float64) - 128.0) / 128.0
    if np.issubdtype(x.dtype, np.signedinteger):
        bits = np.iinfo(x.dtype).bits
        return x.astype(np.float64) / float(2 ** (bits - 1))
    raise TypeError(f"Tipo de amostra não suportado: {x.dtype}")


# ---------------------------------------------------------------------------
# Gravação (Fase 6)
# ---------------------------------------------------------------------------
class ErroSaturacao(ValueError):
    """O sinal excede a escala cheia e seria ceifado na quantização."""


def quantizar_pcm16(x: np.ndarray) -> tuple[np.ndarray, dict]:
    """Converte float em fundo de escala para int16 (inverso de para_ponto_flutuante).

        q[n] = arredondar(x[n] * 2^15),  limitado a [-32768, 32767]

    O arredondamento ao inteiro mais próximo garante erro <= 1/2 LSB
    (LSB = 2^-15 FS). Se alguma amostra cair fora do intervalo representável,
    lança ErroSaturacao em vez de ceifar silenciosamente.
    Devolve (q, info) com o erro máximo de quantização e a contagem de
    amostras nos valores extremos.
    """
    x = np.asarray(x, dtype=np.float64)
    escalado = np.round(x * 32768.0)
    fora = int(np.sum((escalado > 32767) | (escalado < -32768)))
    if fora:
        raise ErroSaturacao(f"{fora} amostras fora da escala de 16 bits (pico {np.max(np.abs(x)):.4f} FS).")
    q = escalado.astype(np.int16)
    erro = q.astype(np.float64) / 32768.0 - x
    info = {"erro_max_lsb": float(np.max(np.abs(erro)) * 32768.0),
            "erro_rms_dbfs": float(20 * np.log10(max(np.sqrt(np.mean(erro**2)), 1e-300))),
            "amostras_no_extremo": int(np.sum((q == 32767) | (q == -32768)))}
    return q, info


def escrever_wav_pcm16(caminho: Path | str, x: np.ndarray, fs: int) -> dict:
    """Quantiza x para PCM de 16 bits e grava um WAV mono.

    Recusa gravar em audio/originais/ (garantir_caminho_gravacao) e recusa
    sinais que saturariam (ErroSaturacao). Devolve as informações da
    quantização e o SHA-256 do arquivo gravado.
    """
    caminho = garantir_caminho_gravacao(caminho)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("Esperado sinal mono (vetor 1-D).")
    q, info = quantizar_pcm16(x)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(caminho, int(fs), q)
    info["sha256"] = calcular_sha256(caminho)
    return info

