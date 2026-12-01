"""Etapa 4c — Formas Diretas I e II, diagramas, complexidade e decisão sobre a cascata (PROMPT 2.4; O5-O8, C1).

Realizações comparadas, para cada filtro:
  * FD-I global e FD-II global (coeficientes expandidos de ordem N);
  * cascata de seções em FD-I e cascata de seções em FD-II.

Verificações (Seção 7.1, O5/O6): saída igual à referência para impulso,
senoides e trecho de áudio. Referências:
  * scipy (lfilter para as globais, sosfilt para as cascatas): mesma
    aritmética de precisão dupla, outra implementação;
  * "exata": a cascata calculada em mpmath com 40 dígitos, a partir dos
    mesmos coeficientes das seções — isola o erro de cada realização.

Decisão C1 (Seção 7.2) registrada em dados/parametros/e4c_decisao_estrutura.json.

Uso:  .venv/Scripts/python.exe codigo/etapas/e4c_estruturas.py
"""

import inspect
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal  # noqa: E402

from pds import config, diagramas as dg, equacao_diferencas as ed, espectro, estruturas as es  # noqa: E402
from pds import graficos, io_audio, tabelas  # noqa: E402

ROTULOS = {"pb_tuba": "Passa-baixas (tuba)", "pa_flautim": "Passa-altas (flautim)"}
REALIZACOES = ("FD-I global", "FD-II global", "Cascata FD-I", "Cascata FD-II")


def cascata_mp(sos, ganho, x, dps=40):
    """Cascata calculada em mpmath (referência 'exata' para os coeficientes dados)."""
    mp.mp.dps = dps
    sinal = [mp.mpf(float(v)) for v in x]
    for linha in np.asarray(sos, float):
        b = [mp.mpf(float(v)) for v in linha[:3]]
        a = [mp.mpf(float(v)) for v in linha[3:]]
        w1 = w2 = mp.mpf(0)
        saida = []
        for xn in sinal:
            w0 = xn - a[1] * w1 - a[2] * w2
            saida.append(b[0] * w0 + b[1] * w1 + b[2] * w2)
            w2, w1 = w1, w0
        sinal = saida
    g = mp.mpf(float(ganho))
    return np.array([float(g * v) for v in sinal])


def realizar(nome, sos, g, b, a, x):
    if nome == "FD-I global":
        return es.forma_direta_1(b, a, x)
    if nome == "FD-II global":
        return es.forma_direta_2(b, a, x)
    return es.cascata(sos, g, x, "FD-I" if nome.endswith("FD-I") else "FD-II")


def referencia_scipy(nome, sos, g, b, a, x):
    return signal.lfilter(b, a, x) if nome.endswith("global") else g * signal.sosfilt(sos, x)


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def main() -> int:
    print("== Etapa 4c: estruturas digitais (FD-I, FD-II, cascata) ==")
    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade inicial: OK")
    arquivos = []

    e4a = json.loads((config.DIR_INTERMEDIARIOS / "e4a_filtros_digitais.json").read_text(encoding="utf-8"))
    e4b = json.loads((config.DIR_INTERMEDIARIOS / "e4b_equacoes_diferencas.json").read_text(encoding="utf-8"))
    e3 = json.loads((config.DIR_INTERMEDIARIOS / "e3_filtros_analogicos.json").read_text(encoding="utf-8"))
    fs = float(e4a["fs_hz"])
    esp = e3["filtros"]["pb_tuba"]["especificacao"]
    f_tuba, f_flautim = esp["f_p_hz"], esp["f_st_hz"]

    # ----------------------------------------------- trecho de áudio (dados)
    # Janela de 1 s do Sinal 1 em que os DOIS instrumentos estão mais presentes:
    # maximiza o menor entre a potência abaixo da borda da tuba e acima da
    # borda do flautim (FFT de cada janela, passo de 0,1 s).
    _, a1 = io_audio.ler_wav(config.caminho_original("sinal1"))
    x1 = espectro.remover_dc(io_audio.para_ponto_flutuante(a1))
    n_jan, passo = int(fs), int(0.1 * fs)
    f_j = np.fft.rfftfreq(n_jan, 1 / fs)
    melhor, inicio_trecho = -np.inf, 0
    for i0 in range(0, len(x1) - n_jan, passo):
        e = np.abs(np.fft.rfft(x1[i0:i0 + n_jan])) ** 2
        criterio = min(e[f_j <= f_tuba].sum(), e[f_j >= f_flautim].sum())
        if criterio > melhor:
            melhor, inicio_trecho = criterio, i0
    trecho = x1[inicio_trecho:inicio_trecho + n_jan]

    n_imp = int(e4b["filtros"]["pb_tuba"]["n_impulso"])
    f_sen = {"componente mais forte da tuba": float(e4b["frequencias_teste_hz"]["componente mais forte da tuba"]),
             "componente mais forte do flautim": float(e4b["frequencias_teste_hz"]["componente mais forte do flautim"])}
    n_sen = n_imp + 4800
    sinais = {"impulso": ed.impulso(n_imp)}
    for desc, f in f_sen.items():
        sinais[f"senoide {f:g} Hz ({desc})"] = np.cos(2 * np.pi * f * np.arange(n_sen) / fs)
    sinais["trecho de áudio (Sinal 1, 1 s)"] = trecho

    linhas_ver, linhas_cpx, erros_trecho, saida = [], [], {}, {}
    for chave, f4 in e4a["filtros"].items():
        sos, g = np.array(f4["sos"]), float(f4["ganho"])
        b, a = np.array(f4["polinomio_b"]), np.array(f4["polinomio_a"])
        ref_exata = cascata_mp(sos, g, trecho)
        saidas = {}
        for nome in REALIZACOES:
            for sinal_nome, x in sinais.items():
                y = realizar(nome, sos, g, b, a, x)
                y_ref = referencia_scipy(nome, sos, g, b, a, x)
                linha = {"filtro": ROTULOS[chave], "realizacao": nome, "sinal": sinal_nome,
                         "erro_max_vs_scipy": float(np.max(np.abs(y - y_ref)))}
                if sinal_nome.startswith("trecho"):
                    saidas[nome] = y
                    err = y - ref_exata
                    linha["erro_max_vs_exata"] = float(np.max(np.abs(err)))
                    linha["erro_rms_relativo_vs_exata_db"] = float(20 * np.log10(max(rms(err), 1e-300) / rms(ref_exata)))
                    linha["erro_rms_vs_exata_dbfs"] = float(20 * np.log10(max(rms(err), 1e-300)))
                linhas_ver.append(linha)
            # complexidade
            if nome.endswith("global"):
                c = es.contagem_operacoes(b, a, nome.split()[0])
                gmax = es.ganho_maximo_no_interno(a) if nome.startswith("FD-II") else np.nan
            else:
                c = es.contagem_cascata(sos, g, nome.split()[1])
                gmax = (max(es.ganho_maximo_no_interno(l[3:] if l[5] != 0 else l[3:5]) for l in sos)
                        if nome.endswith("FD-II") else np.nan)
            linhas_cpx.append({"filtro": ROTULOS[chave], "realizacao": nome, **c,
                               "ganho_max_no_interno_db": round(20 * np.log10(gmax), 2) if gmax == gmax else np.nan})
        # FD-I e FD-II produzem a mesma saída?
        saida[chave] = {
            "fdI_vs_fdII_global_max": float(np.max(np.abs(saidas["FD-I global"] - saidas["FD-II global"]))),
            "fdI_vs_fdII_cascata_max": float(np.max(np.abs(saidas["Cascata FD-I"] - saidas["Cascata FD-II"]))),
        }
        erros_trecho[chave] = {nome: saidas[nome] - ref_exata for nome in REALIZACOES}
        erros_trecho[chave]["_ref"] = ref_exata

    df_ver, df_cpx = pd.DataFrame(linhas_ver), pd.DataFrame(linhas_cpx)
    arquivos.append(tabelas.salvar_tabela_csv(df_ver, "tab_e4c_verificacao_estruturas"))
    arquivos.append(tabelas.salvar_tabela_csv(df_cpx, "tab_e4c_complexidade"))

    # --------------------------------------------------------- decisão C1
    tre = df_ver[df_ver["sinal"].str.startswith("trecho")].set_index(["filtro", "realizacao"])
    c1a = {c: e4a["filtros"][c]["dados_para_c1"] for c in e4a["filtros"]}
    evid = {
        "C1a_polos_proximos": {c: {"maior_raio": v["maior_raio_polo"], "menor_dist_z1": v["menor_distancia_polo_a_z1"]}
                               for c, v in c1a.items()},
        "C1b_erro_forma_direta": {f: {r: tre.loc[(f, r), "erro_rms_vs_exata_dbfs"] for r in REALIZACOES}
                                  for f in ROTULOS.values()},
        "C1c_deslocamento_polos_7_algarismos": {c: {"forma_expandida": v["desvio_polos_coef_7_algarismos_forma_expandida"],
                                                    "secoes": v["desvio_polos_coef_7_algarismos_secoes"],
                                                    "polos_instaveis_expandida": v["polos_instaveis_forma_expandida_7_algarismos"]}
                                                for c, v in c1a.items()},
        "fase_4b_senoides_forma_global_pa": "rejeição de ~26 dB em vez de >= 60 dB (tab_e4b_senoides.csv)",
    }
    # Limite: o erro numérico deve ficar abaixo do ruído de quantização do formato
    # de saída (WAV de 16 bits, Fase 6): q/sqrt(12), q = 2^-15 FS  ->  -101,1 dBFS.
    limite_db = float(20 * np.log10(2.0 ** -15 / np.sqrt(12)))
    cand = []
    for r in ("Cascata FD-I", "Cascata FD-II"):
        piores = max(tre.loc[(f, r), "erro_rms_vs_exata_dbfs"] for f in ROTULOS.values())
        regs = int(df_cpx[df_cpx["realizacao"] == r]["registradores"].sum())
        cand.append((r, piores, regs))
    aceitas = [c for c in cand if c[1] <= limite_db]
    aceitas.sort(key=lambda t: (t[2], t[1]))
    escolhida = aceitas[0][0] if aceitas else None
    globais_ok = {f: {r: bool(tre.loc[(f, r), "erro_rms_vs_exata_dbfs"] <= limite_db) for r in ("FD-I global", "FD-II global")}
                  for f in ROTULOS.values()}
    decisao = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "criterio_C1": "Cascata obrigatória se a forma direta for numericamente frágil: polos próximos entre si "
                       "ou do círculo unitário; erro numérico relevante da forma direta; deslocamento "
                       "significativo dos polos ao arredondar coeficientes (PLANEJAMENTO_FASE0.md, Seção 7.2).",
        "evidencias": evid,
        "formas_diretas_globais_atendem_limite": globais_ok,
        "cascata_obrigatoria": True,
        "limite_erro_dbfs": limite_db,
        "justificativa_limite": "Ruído de quantização de um WAV de 16 bits (q/sqrt(12), q = 2^-15 FS), formato de "
                                "exportação da Fase 6: um erro numérico abaixo dele não altera o arquivo final.",
        "regra_escolha_estrutura_das_secoes": "1) erro RMS em relação à referência exata <= limite nos dois filtros; "
                                              "2) menor número de registradores; 3) menor erro.",
        "candidatas": [{"realizacao": r, "pior_erro_db": e, "registradores_total": n} for r, e, n in cand],
        "estrutura_adotada": escolhida,
    }
    destino = io_audio.garantir_caminho_gravacao(config.DIR_PARAMETROS / "e4c_decisao_estrutura.json")
    destino.write_text(json.dumps(decisao, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    arquivos.append(destino)

    # -------------------------------------------------------------- figuras
    graficos.configurar_estilo_ieee()
    simb_b = ["$b_0$", "$b_1$", "$b_2$", "$b_N$"]
    simb_a = ["$-a_1$", "$-a_2$", "$-a_N$"]
    fig, eixos = plt.subplots(1, 2, figsize=(graficos.LARGURA_PAGINA_IN, 2.3))
    dg.diagrama_fd1(eixos[0], simb_b, simb_a, reticencias=True)
    dg.diagrama_fd2(eixos[1], simb_b, simb_a, reticencias=True)
    eixos[0].set_title("(a) Forma Direta I", loc="left")
    eixos[1].set_title("(b) Forma Direta II (canônica)", loc="left")
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e4_diagramas_formas_diretas")

    s1 = np.array(e4a["filtros"]["pb_tuba"]["sos"])[0]
    rb = [dg.rotulo_numerico(v) for v in s1[:3]]
    ra = [dg.rotulo_numerico(-v) for v in s1[4:6]]
    fig, eixos = plt.subplots(1, 2, figsize=(graficos.LARGURA_PAGINA_IN, 1.75))
    dg.diagrama_fd1(eixos[0], rb, ra, ramo=2.1, entrada="x_1[n]", saida="y_1[n]")
    dg.diagrama_fd2(eixos[1], rb, ra, ramo=2.1, entrada="x_1[n]", saida="y_1[n]")
    eixos[0].set_title("(a) Seção 1 do passa-baixas em FD-I", loc="left")
    eixos[1].set_title("(b) Seção 1 do passa-baixas em FD-II", loc="left")
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e4_diagrama_secao")

    fig, eixos = plt.subplots(2, 1, figsize=(graficos.LARGURA_PAGINA_IN, 1.6))
    for eixo, chave, letra in zip(eixos, ROTULOS, "ab"):
        sos = np.array(e4a["filtros"][chave]["sos"])
        rot = [f"$H_{{{i}}}(z)$\n{'2ª' if l[5] != 0 else '1ª'} ordem" for i, l in enumerate(sos, 1)]
        dg.diagrama_cascata(eixo, rot)
        eixo.set_title(f"({letra}) {ROTULOS[chave]}: {len(sos)} seções (g = 1)", loc="left")
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e4_diagrama_cascata")

    estilos = {"FD-I global": ("0.55", ":"), "FD-II global": ("0.55", "-"),
               "Cascata FD-I": ("black", ":"), "Cascata FD-II": ("black", "-")}
    fig, eixos = plt.subplots(2, 1, figsize=(graficos.LARGURA_COLUNA_IN, 3.6), sharex=True)
    t = np.arange(n_jan) / fs * 1e3
    for eixo, chave, letra in zip(eixos, ROTULOS, "ab"):
        ref = erros_trecho[chave]["_ref"]
        for nome in REALIZACOES:
            cor_, ls = estilos[nome]
            e = np.abs(erros_trecho[chave][nome]) / rms(ref) + 1e-20
            eixo.semilogy(t[::20], e[::20], color=cor_, ls=ls, label=nome)
        eixo.set_ylim(1e-18, 10)
        eixo.set_ylabel("|erro| / RMS da saída")
        eixo.set_title(f"({letra}) {ROTULOS[chave]}", loc="left")
    eixos[0].legend(loc="center right", frameon=False, fontsize=6, ncol=2)
    eixos[-1].set_xlabel("Tempo no trecho (ms)")
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e4_erro_estruturas")

    d2 = io_audio.garantir_caminho_gravacao(config.DIR_INTERMEDIARIOS / "e4c_estruturas.json")
    d2.write_text(json.dumps({"gerado_em": datetime.now().isoformat(timespec="seconds"),
                              "trecho": {"sinal": "Sinal 1", "inicio_s": inicio_trecho / fs, "duracao_s": n_jan / fs,
                                         "criterio": "maximiza min(potência < borda da tuba, potência > borda do flautim)"},
                              # referência "exata" do erro das realizações: a cascata em aritmética de precisão
                              # estendida (mpmath), com os mesmos coeficientes (valor citado no artigo)
                              "referencia_exata": {"metodo": "cascata em mpmath",
                                                   "algarismos_significativos": inspect.signature(cascata_mp)
                                                   .parameters["dps"].default},
                              "fdI_vs_fdII": saida}, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    arquivos.append(d2)

    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade final: OK\n")
    pd.set_option("display.width", 250)
    print(f"Trecho: Sinal 1, {inicio_trecho / fs:.1f} s a {(inicio_trecho + n_jan) / fs:.1f} s")
    print("\nVerificação:\n" + df_ver.to_string(index=False))
    print("\nComplexidade:\n" + df_cpx.to_string(index=False))
    print("\nFD-I × FD-II:", json.dumps(saida))
    print("\nDecisão:", json.dumps({k: decisao[k] for k in ("formas_diretas_globais_atendem_limite", "candidatas",
                                                         "estrutura_adotada")}, ensure_ascii=False, default=float))
    print("\nArquivos gerados:")
    for q in arquivos:
        print("  ", Path(q).relative_to(config.RAIZ))
    return 0 if escolhida else 1


if __name__ == "__main__":
    sys.exit(main())
