"""Etapa 1 — Importação e caracterização dos sinais (PROMPT, seção 2.1; 0,5 ponto).

Fluxo:
  1. Confere a integridade dos originais (SHA-256) — aborta se divergir.
  2. Para cada sinal: lê o cabeçalho WAV "à mão" e as amostras via scipy,
     e confere as duas leituras entre si (validação por duas vias).
  3. Calcula as estatísticas gerais no domínio do tempo.
  4. Grava: tabela CSV, dados intermediários (JSON) e figura no tempo.
  5. Confere novamente a integridade ao final.

Não realiza análise espectral nem filtragem (fases posteriores).

Uso:  .venv/Scripts/python.exe codigo/etapas/e1_importacao.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # acesso a codigo/pds

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pds import caracterizacao, config, graficos, io_audio, tabelas  # noqa: E402


def conferir_leituras(cab: dict, fs: int, x: np.ndarray) -> dict:
    """Compara o cabeçalho lido à mão com o resultado do scipy.

    Cada item é um critério de validação da Fase 1 (PLANEJAMENTO_FASE0.md,
    Seção 10): metadados conferidos por dois meios.
    """
    canais_scipy = 1 if x.ndim == 1 else x.shape[1]
    bits_scipy = x.dtype.itemsize * 8
    n_scipy = x.shape[0]
    bytes_por_amostra = cab["bits_por_amostra"] // 8
    return {
        "formato_pcm_inteiro": cab["codigo_formato"] == 1,
        "fs_cabecalho_igual_scipy": cab["fs_hz"] == fs,
        "canais_cabecalho_igual_scipy": cab["canais"] == canais_scipy,
        "bits_cabecalho_igual_scipy": cab["bits_por_amostra"] == bits_scipy,
        "amostras_cabecalho_igual_scipy": cab["amostras_por_canal"] == n_scipy,
        # tamanho do bloco de dados = N * canais * bytes por amostra
        "tamanho_dados_consistente": cab["tamanho_dados_bytes"]
        == n_scipy * canais_scipy * bytes_por_amostra,
        # taxa de bytes = fs * alinhamento de bloco
        "taxa_bytes_consistente": cab["taxa_bytes_s"] == cab["fs_hz"] * cab["alinhamento_bloco"],
    }


def montar_tabela(res: dict) -> pd.DataFrame:
    """TABLE: características gerais dos sinais (classe: experimental)."""
    s1, s2 = res["sinal1"], res["sinal2"]

    def linha(grandeza, unidade, chave, fmt, origem="estatisticas"):
        return {
            "Grandeza": grandeza,
            "Unidade": unidade,
            "Sinal 1": fmt(s1[origem][chave]),
            "Sinal 2": fmt(s2[origem][chave]),
        }

    inteiro = lambda v: f"{v:d}"  # noqa: E731
    return pd.DataFrame(
        [
            linha("Formato", "—", "codigo_formato", lambda v: "PCM" if v == 1 else str(v), "cabecalho"),
            linha("Taxa de amostragem (fs)", "Hz", "fs_hz", inteiro, "cabecalho"),
            linha("Canais", "—", "canais", inteiro, "cabecalho"),
            linha("Resolução", "bit", "bits_por_amostra", inteiro, "cabecalho"),
            linha("Número de amostras (N)", "—", "amostras", inteiro),
            linha("Duração (N/fs)", "s", "duracao_s", lambda v: f"{v:.6f}"),
            linha("Valor mínimo", "FS", "minimo", lambda v: f"{v:.6f}"),
            linha("Valor máximo", "FS", "maximo", lambda v: f"{v:.6f}"),
            linha("Valor de pico", "dBFS", "pico_dbfs", lambda v: f"{v:.2f}"),
            linha("Nível DC (média)", "FS", "nivel_dc", lambda v: f"{v:.3e}"),
            linha("RMS", "dBFS", "rms_dbfs", lambda v: f"{v:.2f}"),
            linha("Fator de crista", "dB", "fator_crista_db", lambda v: f"{v:.2f}"),
            linha("Amostras exatamente nulas", "—", "amostras_nulas", inteiro),
            linha("Amostras nulas consecutivas no início", "—", "nulas_no_inicio", inteiro),
            linha("Amostras nulas consecutivas no fim", "—", "nulas_no_fim", inteiro),
            linha("Amostras no extremo negativo (−32768)", "—", "no_minimo", inteiro, "extremos"),
            linha("Amostras no extremo positivo (+32767)", "—", "no_maximo", inteiro, "extremos"),
        ]
    )


def gerar_figura(sinais: dict) -> list[Path]:
    """Fig.: formas de onda dos dois sinais no domínio do tempo.

    Eixos compartilhados (mesma escala de tempo e de amplitude) para que os
    níveis dos dois sinais possam ser comparados visualmente.
    """
    import matplotlib.pyplot as plt

    graficos.configurar_estilo_ieee()
    fig, eixos = plt.subplots(2, 1, sharex=True, sharey=True,
                              figsize=(graficos.LARGURA_COLUNA_IN, 2.6))
    pico_max = max(np.max(np.abs(d["x"])) for d in sinais.values())
    for eixo, (letra, (chave, d)) in zip(eixos, zip("ab", sinais.items())):
        t = np.arange(d["x"].size) / d["fs"]  # t[n] = n / fs, em segundos
        eixo.plot(t, d["x"], color="black", rasterized=True)  # traço rasterizado no PDF
        eixo.set_title(f"({letra}) {config.SINAIS[chave]['rotulo']}", loc="left")
        eixo.set_ylabel("Amplitude (FS)")
        eixo.set_xlim(0, t[-1])
        eixo.set_ylim(-1.05 * pico_max, 1.05 * pico_max)
    eixos[-1].set_xlabel("Tempo (s)")
    fig.tight_layout()
    return graficos.salvar_figura(fig, "fig_e1_formas_onda")


def main() -> int:
    print("== Etapa 1: importação e caracterização ==")

    # 1. Integridade antes de qualquer leitura de amostras
    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade inicial: OK")

    resultados, sinais = {}, {}
    todas_ok = True
    for chave in config.SINAIS:
        caminho = config.caminho_original(chave)
        cab = io_audio.ler_cabecalho_wav(caminho)          # via 1: biblioteca padrão
        fs, x_int = io_audio.ler_wav(caminho)               # via 2: scipy
        checagens = conferir_leituras(cab, fs, x_int)
        todas_ok &= all(checagens.values())
        if x_int.ndim != 1:
            raise NotImplementedError("Fase 1 planejada para sinais mono (confirmado no cabeçalho).")
        x = io_audio.para_ponto_flutuante(x_int)
        resultados[chave] = {
            "arquivo": caminho.name,
            "cabecalho": cab,
            "tipo_amostra_scipy": str(x_int.dtype),
            "checagens_duas_vias": checagens,
            "estatisticas": caracterizacao.estatisticas_tempo(x, fs),
            "extremos": caracterizacao.contar_extremos_inteiros(x_int),
        }
        sinais[chave] = {"fs": fs, "x": x}
        situacao = "OK" if all(checagens.values()) else "FALHA"
        print(f"{caminho.name}: leituras conferidas por duas vias -> {situacao}")
        for nome, ok in checagens.items():
            print(f"    [{'OK' if ok else 'FALHA'}] {nome}")

    # 3–4. Saídas
    df = montar_tabela(resultados)
    csv = tabelas.salvar_tabela_csv(df, "tab_e1_caracteristicas")
    figs = gerar_figura(sinais)

    config.DIR_INTERMEDIARIOS.mkdir(parents=True, exist_ok=True)
    destino_json = io_audio.garantir_caminho_gravacao(
        config.DIR_INTERMEDIARIOS / "e1_caracterizacao.json"
    )
    saida = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "classe_dos_resultados": "experimental",
        "convencoes": {
            "normalizacao": "x_norm = x_int / 2^(B-1) (fundo de escala = 1,0)",
            "dBFS": "20*log10(valor), fundo de escala = 1,0",
        },
        "sinais": resultados,
        "todas_checagens_ok": bool(todas_ok),
    }
    destino_json.write_text(json.dumps(saida, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. Integridade ao final
    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade final: OK")

    print("\n" + tabelas.para_markdown(df))
    print("\nArquivos gerados:")
    for p in [csv, destino_json, *figs]:
        print("  ", p.relative_to(config.RAIZ))
    return 0 if todas_ok else 2


if __name__ == "__main__":
    sys.exit(main())
