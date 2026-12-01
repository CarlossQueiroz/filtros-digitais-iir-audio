"""Etapa 6 — Exportação dos sinais filtrados em WAV (PROMPT 2.6).

Arquivos (audio/filtrados/), todos PCM 16 bits, 48 kHz, mono (mesmo formato dos
originais), sem normalização (níveis comparáveis aos originais):
  * Sinal2_filtrado_reducao_ruido.wav       — saída do filtro de ruído (Etapa 5)
  * Sinal1_separado_tuba_passa_baixas.wav   — Sinal 1 pelo passa-baixas (Etapas 3-4)
  * Sinal1_separado_flautim_passa_altas.wav — Sinal 1 pelo passa-altas (Etapas 3-4)

Os filtros de separação são aplicados com a mesma implementação própria
validada (cascata FD-II, Fase 4c). Cada arquivo é relido por duas vias
(scipy e cabeçalho RIFF lido à mão) e conferido: formato, duração, saturação,
erro de quantização e, no Sinal 2, as métricas da Etapa 5 a partir do arquivo.

Uso:  .venv/Scripts/python.exe codigo/etapas/e6_exportacao.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pds import config, espectro, estruturas as es, io_audio, metricas as mt, tabelas  # noqa: E402

DECISOES = {
    "formato": {"valor": "WAV PCM inteiro, 16 bits, 48 kHz, mono",
                "justificativa": "Mesmo formato dos originais: comparação direta e reprodução em qualquer tocador. "
                                 "A taxa de amostragem é preservada (PROMPT 2.6)."},
    "normalizacao": {"valor": "nenhuma",
                     "justificativa": "Mantém os níveis comparáveis aos dos originais; nenhum sinal satura "
                                      "(pico < 1 FS), então não há motivo para alterar o ganho."},
    "dither": {"valor": "não aplicado",
               "justificativa": "Erro de quantização <= 1/2 LSB, RMS ~ -101 dBFS, mais de 60 dB abaixo do ruído "
                                "remanescente no Sinal 2 filtrado (-37,8 dBFS, Etapa 5). Sem dither, os arquivos são "
                                "reproduzíveis bit a bit."},
    "nivel_dc": {"valor": "removido antes da filtragem (como nas Etapas 2-5)",
                 "justificativa": "O nível DC dos originais é de ~-2e-5 FS; removê-lo não altera o conteúdo audível."},
}


def main() -> int:
    print("== Etapa 6: exportação dos sinais filtrados ==")
    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade inicial: OK")
    arquivos = []

    e4a = json.loads((config.DIR_INTERMEDIARIOS / "e4a_filtros_digitais.json").read_text(encoding="utf-8"))
    e5 = json.loads((config.DIR_INTERMEDIARIOS / "e5_filtro_ruido.json").read_text(encoding="utf-8"))
    cor = json.loads((config.DIR_INTERMEDIARIOS / "e2_correspondencia_ruido.json").read_text(encoding="utf-8"))
    met5 = pd.read_csv(config.DIR_TABELAS / "tab_e5_metricas.csv")
    dec = json.loads((config.DIR_PARAMETROS / "e4c_decisao_estrutura.json").read_text(encoding="utf-8"))
    estrutura = dec["estrutura_adotada"].split()[-1]

    fs1, a1 = io_audio.ler_wav(config.caminho_original("sinal1"))
    fs2, a2 = io_audio.ler_wav(config.caminho_original("sinal2"))
    x1 = espectro.remover_dc(io_audio.para_ponto_flutuante(a1))
    x2 = espectro.remover_dc(io_audio.para_ponto_flutuante(a2))
    sinal5 = np.load(config.DIR_INTERMEDIARIOS / "e5_sinal2_filtrado.npz")
    y_ruido, d5 = sinal5["y"], int(sinal5["atraso_amostras"])
    if float(sinal5["fs"]) != fs2:
        raise RuntimeError("fs do sinal filtrado difere da do Sinal 2.")

    saidas = {
        "Sinal2_filtrado_reducao_ruido.wav": {
            "origem": "Sinal 2", "filtro": "Passa-baixas Chebyshev II, N = 9 (Etapa 5), cascata FD-II",
            "sinal": y_ruido, "fs": fs2},
        "Sinal1_separado_tuba_passa_baixas.wav": {
            "origem": "Sinal 1", "filtro": "Passa-baixas Chebyshev II, N = 11 (Etapas 3-4), cascata FD-II",
            "sinal": es.cascata(np.array(e4a["filtros"]["pb_tuba"]["sos"]), e4a["filtros"]["pb_tuba"]["ganho"], x1, estrutura),
            "fs": fs1},
        "Sinal1_separado_flautim_passa_altas.wav": {
            "origem": "Sinal 1", "filtro": "Passa-altas Chebyshev II, N = 12 (Etapas 3-4), cascata FD-II",
            "sinal": es.cascata(np.array(e4a["filtros"]["pa_flautim"]["sos"]), e4a["filtros"]["pa_flautim"]["ganho"], x1, estrutura),
            "fs": fs1},
    }

    linhas, registro = [], {}
    n_ref = len(x2)
    for nome, s in saidas.items():
        caminho = config.DIR_AUDIO_FILTRADOS / nome
        info = io_audio.escrever_wav_pcm16(caminho, s["sinal"], s["fs"])
        # releitura por duas vias
        fs_l, q = io_audio.ler_wav(caminho)
        cab = io_audio.ler_cabecalho_wav(caminho)
        xr = io_audio.para_ponto_flutuante(q)
        err = float(np.max(np.abs(xr - s["sinal"])) * 32768.0)
        linha = {
            "arquivo": nome, "origem": s["origem"], "filtro": s["filtro"],
            "fs_hz": fs_l, "fs_cabecalho_hz": cab["fs_hz"], "canais": cab["canais"],
            "bits": cab["bits_por_amostra"], "formato_pcm": cab["codigo_formato"] == 1,
            "amostras": cab["amostras_por_canal"], "duracao_s": round(cab["amostras_por_canal"] / fs_l, 3),
            "pico_dbfs": round(20 * np.log10(np.max(np.abs(xr))), 2),
            "rms_dbfs": round(20 * np.log10(np.sqrt(np.mean(xr**2))), 2),
            "amostras_no_extremo": info["amostras_no_extremo"],
            "erro_quantizacao_max_lsb": round(err, 4), "erro_quantizacao_rms_dbfs": round(info["erro_rms_dbfs"], 2),
            "tamanho_bytes": cab["tamanho_arquivo_bytes"], "sha256": info["sha256"],
        }
        linha["confere"] = bool(linha["fs_hz"] == fs2 == linha["fs_cabecalho_hz"] and linha["canais"] == 1
                                and linha["bits"] == 16 and linha["formato_pcm"] and linha["amostras"] == n_ref
                                and linha["amostras_no_extremo"] == 0 and err <= 0.5 + 1e-9)
        linhas.append(linha)
        registro[nome] = {"sha256": info["sha256"], "tamanho_bytes": cab["tamanho_arquivo_bytes"]}
        arquivos.append(caminho)
    df = pd.DataFrame(linhas)
    arquivos.append(tabelas.salvar_tabela_csv(df, "tab_e6_arquivos_exportados"))

    # métricas da Etapa 5 recalculadas a partir do ARQUIVO exportado
    _, q2 = io_audio.ler_wav(config.DIR_AUDIO_FILTRADOS / "Sinal2_filtrado_reducao_ruido.wav")
    y_arq = io_audio.para_ponto_flutuante(q2)
    r = float(cor["criterios"]["C3"]["evidencia"]["ganho_global"]) * x1
    r_al, y_al = mt.alinhar(r, y_arq, d5)
    snr_arq = mt.snr_referencia(r_al, y_al)
    snr_e5 = float(met5.loc[met5["metrica"] == "SNR em relação à referência", "depois"].iloc[0])
    ini_fim = n_ref - 7993 + 3000
    rms_fim_arq = 20 * np.log10(np.std(y_arq[ini_fim:]))
    rms_fim_e5 = float(met5.loc[met5["metrica"].str.startswith("RMS no trecho final"), "depois"].iloc[0])
    conferencia = {"snr_referencia_do_arquivo_db": snr_arq, "snr_referencia_etapa5_db": snr_e5,
                   "diferenca_snr_db": snr_arq - snr_e5, "rms_trecho_final_arquivo_dbfs": rms_fim_arq,
                   "rms_trecho_final_etapa5_dbfs": rms_fim_e5}

    # separação: soma tuba + flautim deve reconstruir o Sinal 1 fora da faixa de transição
    _, qt = io_audio.ler_wav(config.DIR_AUDIO_FILTRADOS / "Sinal1_separado_tuba_passa_baixas.wav")
    _, qf = io_audio.ler_wav(config.DIR_AUDIO_FILTRADOS / "Sinal1_separado_flautim_passa_altas.wav")
    pt, pf, p1 = (np.mean(io_audio.para_ponto_flutuante(v) ** 2) for v in (qt, qf, a1))
    separacao = {"potencia_tuba_dbfs": float(10 * np.log10(pt)), "potencia_flautim_dbfs": float(10 * np.log10(pf)),
                 "potencia_sinal1_dbfs": float(10 * np.log10(np.mean(x1**2))),
                 "fracao_potencia_tuba_mais_flautim_pct": float(100 * (pt + pf) / np.mean(x1**2))}

    destino = io_audio.garantir_caminho_gravacao(config.DIR_INTERMEDIARIOS / "e6_exportacao.json")
    destino.write_text(json.dumps({"gerado_em": datetime.now().isoformat(timespec="seconds"), "decisoes": DECISOES,
                                   "arquivos": registro, "conferencia_metricas_etapa5": conferencia,
                                   "separacao": separacao, "todos_conferem": bool(df["confere"].all())},
                                  indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    arquivos.append(destino)

    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade final dos originais: OK\n")
    pd.set_option("display.width", 250)
    print(df.drop(columns=["sha256", "filtro"]).to_string(index=False))
    print("\nSHA-256:")
    for k, v in registro.items():
        print(f"  {k}: {v['sha256']}")
    print("\nMétricas a partir do arquivo:", json.dumps(conferencia, default=float))
    print("Separação:", json.dumps(separacao, default=float))
    print("\nArquivos gerados:")
    for q in arquivos:
        print("  ", Path(q).relative_to(config.RAIZ))
    return 0 if df["confere"].all() and abs(conferencia["diferenca_snr_db"]) < 0.01 else 1


if __name__ == "__main__":
    sys.exit(main())
