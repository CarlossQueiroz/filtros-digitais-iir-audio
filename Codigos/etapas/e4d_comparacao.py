"""Etapa 4d — Comparação analógico × digital (V1, V2) e consolidação (PROMPT 2.4; O9, O10).

PLANEJAMENTO_FASE0.md, Seção 4.5:
  * V1 — exatidão da transformação: H(e^{jw}) × H'_a(jW) com W = (2/T) tan(w/2).
    Esperado: coincidência em módulo, fase e atraso de grupo até a precisão
    numérica (confirma a álgebra da discretização).
  * V2 — preservação das especificações: |H(e^{j2 pi f/fs})| × máscara ×
    |H_a(j 2 pi f)| no eixo FÍSICO f (Hz), 0 <= f <= fs/2. Esperado: bordas
    atendidas; diferença crescente com f, explicada pela deformação.
Também: atraso de grupo digital × analógico no eixo físico (a fase também é
deformada, Seção 4.4, consequência 4) e a tabela-resumo dos filtros (O10).

O filtro digital é avaliado pela cascata de seções (estrutura adotada na 4c).

Uso:  .venv/Scripts/python.exe codigo/etapas/e4d_comparacao.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from pds import analogico as an, config, discretizacao as dz, graficos, io_audio, tabelas  # noqa: E402

ROTULOS = {"pb_tuba": "Passa-baixas (tuba)", "pa_flautim": "Passa-altas (flautim)"}


def zpk_de(d):
    return (np.array(d["zeros"]["re"]) + 1j * np.array(d["zeros"]["im"]),
            np.array(d["polos"]["re"]) + 1j * np.array(d["polos"]["im"]), float(d.get("ganho_k", d.get("ganho_zpk"))))


def db(h):
    return 20 * np.log10(np.maximum(np.abs(h), 1e-300))


def main() -> int:
    print("== Etapa 4d: comparação analógico × digital (V1, V2) e consolidação ==")
    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade inicial: OK")
    arquivos = []

    e3 = json.loads((config.DIR_INTERMEDIARIOS / "e3_filtros_analogicos.json").read_text(encoding="utf-8"))
    e4a = json.loads((config.DIR_INTERMEDIARIOS / "e4a_filtros_digitais.json").read_text(encoding="utf-8"))
    dec = json.loads((config.DIR_PARAMETROS / "e4c_decisao_estrutura.json").read_text(encoding="utf-8"))
    fs = float(e4a["fs_hz"])
    nyq, K = fs / 2, 2 * fs

    linhas_v1, linhas_v2, linhas_dif, linhas_res, curvas = [], [], [], [], {}
    for chave, f3 in e3["filtros"].items():
        f4 = e4a["filtros"][chave]
        tipo, esp = f3["tipo"], f3["especificacao"]
        sos, g = np.array(f4["sos"]), float(f4["ganho"])
        zd, pd_, _ = zpk_de({"zeros": f4["zeros"], "polos": f4["polos"], "ganho_zpk": f4["ganho_zpk"]})
        za, pa, ka = zpk_de(f3["H_a"])
        zp, pp, kp = zpk_de(f3["H'_a"])

        # ------------------------------------------------------------- V1
        omega = np.logspace(-3, np.log10(np.pi - 1e-4), 20000)
        h_d = dz.resposta_sos(sos, g, omega)
        W = K * np.tan(omega / 2)                       # frequência analógica correspondente (rad/s)
        h_p = an.resposta_frequencia(zp, pp, kp, W)
        valido = np.abs(h_p) > 1e-6                     # fase e erro relativo só onde |H| > -120 dB
        dfase = np.degrees(np.angle(h_d[valido] / h_p[valido]))
        tau_d = dz.atraso_grupo_z(zd, pd_, omega)       # amostras
        # fase digital = fase analógica em W(w) -> tau_d = tau_a(W) dW/dw, dW/dw = (K/2)/cos^2(w/2)
        tau_map = an.atraso_grupo(zp, pp, kp, W) * (K / 2) / np.cos(omega / 2) ** 2
        no_circulo = np.abs(np.angle(zd[np.abs(np.abs(zd) - 1) < 1e-9]))
        longe = np.all(np.abs(omega[:, None] - no_circulo[None, :]) > 1e-3, axis=1) & valido
        v1 = {
            "erro_absoluto_max_H": float(np.max(np.abs(h_d - h_p))),
            "erro_relativo_max_H (|H|>-120 dB)": float(np.max(np.abs(h_d[valido] - h_p[valido]) / np.abs(h_p[valido]))),
            "erro_fase_max_graus (|H|>-120 dB)": float(np.max(np.abs(dfase))),
            "erro_relativo_max_atraso_grupo": float(np.max(np.abs(tau_d[longe] - tau_map[longe]) / np.abs(tau_map[longe]))),
        }
        for k_, v in v1.items():
            linhas_v1.append({"filtro": ROTULOS[chave], "grandeza": k_, "valor": v, "pontos": int(len(omega))})

        # ------------------------------------------------------------- V2
        f = np.unique(np.concatenate([np.linspace(0, nyq, 48001), [esp["f_p_hz"], esp["f_st_hz"]]]))  # inclui as bordas
        h_dig = dz.resposta_sos(sos, g, 2 * np.pi * f / fs)
        h_ana = an.resposta_frequencia(za, pa, ka, 2 * np.pi * f)
        a_dig = -db(h_dig)
        if tipo == "passa-baixas":
            m_pass, m_rej = f <= esp["f_p_hz"], f >= esp["f_st_hz"]
        else:
            m_pass, m_rej = f >= esp["f_p_hz"], f <= esp["f_st_hz"]
        a_max_pass, a_min_rej = float(a_dig[m_pass].max()), float(a_dig[m_rej].min())
        atende = bool(a_max_pass <= esp["a_p_db"] + 1e-9 and a_min_rej >= esp["a_s_db"] - 1e-9)
        for borda, fb, a_esp, rel in (("f_p", esp["f_p_hz"], esp["a_p_db"], "<="), ("f_st", esp["f_st_hz"], esp["a_s_db"], ">=")):
            ad = float(-db(dz.resposta_sos(sos, g, [2 * np.pi * fb / fs]))[0])
            aa = float(an.atenuacao_db(za, pa, ka, [2 * np.pi * fb])[0])
            ap_ = float(an.atenuacao_db(zp, pp, kp, [2 * np.pi * an.frequencia_predistorcida(fb, fs)])[0])
            margem = a_esp - ad if rel == "<=" else ad - a_esp
            linhas_v2.append({"filtro": ROTULOS[chave], "borda": borda, "f_hz": round(fb, 3),
                              "especificado": f"A {rel} {a_esp:g} dB", "a_digital_db": round(ad, 4),
                              "a_analogico_Ha_mesma_f_db": round(aa, 4),
                              "a_Hpre_em_F_predistorcida_db": round(ap_, 4),
                              "margem_db": round(margem, 4) + 0.0, "atende": bool(margem >= -1e-9)})
        # diferença digital - analógico no eixo físico (efeito da deformação)
        for fx in (100.0, esp["f_p_hz"], esp["f_st_hz"], 2000.0, 5000.0, 10000.0, 20000.0, 23900.0):
            ad = float(-db(dz.resposta_sos(sos, g, [2 * np.pi * fx / fs]))[0])
            aa = float(an.atenuacao_db(za, pa, ka, [2 * np.pi * fx])[0])
            linhas_dif.append({"filtro": ROTULOS[chave], "f_hz": round(fx, 2),
                               "f_analogica_correspondente_hz": round(float(an.frequencia_predistorcida(fx, fs)), 2),
                               "a_digital_db": round(ad, 3), "a_analogico_db": round(aa, 3),
                               "diferenca_db": round(ad - aa, 3)})

        # ------------------------------------------------ atraso de grupo físico
        f_pb = np.linspace(1.0, esp["f_p_hz"], 3000) if tipo == "passa-baixas" else np.linspace(esp["f_p_hz"], nyq - 1, 3000)
        tau_dig_ms = dz.atraso_grupo_z(zd, pd_, 2 * np.pi * f_pb / fs) / fs * 1e3
        tau_ana_ms = an.atraso_grupo(za, pa, ka, 2 * np.pi * f_pb) * 1e3

        # -------------------------------------------- frequência de corte -3 dB
        lo, hi = sorted([esp["f_p_hz"], esp["f_st_hz"]])
        alvo = 10 * np.log10(2)
        fc_dig = brentq(lambda x: float(-db(dz.resposta_sos(sos, g, [2 * np.pi * x / fs]))[0]) - alvo, lo, hi)
        fc_ana = an.frequencia_atenuacao(za, pa, ka, alvo, 2 * np.pi * lo, 2 * np.pi * hi) / (2 * np.pi)

        linhas_res.append({
            "filtro": ROTULOS[chave], "aproximacao": "Chebyshev II", "ordem": len(pd_),
            "estrutura": dec["estrutura_adotada"], "secoes": int(len(sos)),
            "f_p_hz": round(esp["f_p_hz"], 2), "f_st_hz": round(esp["f_st_hz"], 2),
            "a_p_db": esp["a_p_db"], "a_s_db": esp["a_s_db"],
            "a_max_banda_passante_digital_db": round(a_max_pass, 4),
            "a_min_banda_rejeicao_digital_db": round(a_min_rej, 3),
            "fc_3db_digital_hz": round(fc_dig, 2), "fc_3db_analogico_Ha_hz": round(fc_ana, 2),
            "tau_max_banda_passante_digital_ms": round(float(tau_dig_ms.max()), 3),
            "tau_max_banda_passante_analogico_ms": round(float(tau_ana_ms.max()), 3),
            "maior_raio_polo": round(float(np.max(np.abs(pd_))), 6), "atende_especificacao": atende,
        })
        curvas[chave] = {"omega": omega, "h_d": h_d, "h_p": h_p, "dfase": (omega[valido], dfase),
                         "f": f, "h_dig": h_dig, "h_ana": h_ana, "esp": esp, "tipo": tipo,
                         "f_pb": f_pb, "tau_dig": tau_dig_ms, "tau_ana": tau_ana_ms}

    df_v1, df_v2 = pd.DataFrame(linhas_v1), pd.DataFrame(linhas_v2)
    df_dif, df_res = pd.DataFrame(linhas_dif), pd.DataFrame(linhas_res)
    for df, nome in ((df_v1, "tab_e4d_v1_exatidao"), (df_v2, "tab_e4d_v2_bordas"),
                     (df_dif, "tab_e4d_v2_deformacao"), (df_res, "tab_e4d_resumo_filtros")):
        arquivos.append(tabelas.salvar_tabela_csv(df, nome))
    ok_v1 = bool(df_v1[df_v1["grandeza"].str.startswith("erro_relativo_max_H")]["valor"].max() < 1e-8)
    ok_v2 = bool(df_v2["atende"].all() and df_res["atende_especificacao"].all())

    # -------------------------------------------------------------- figuras
    graficos.configurar_estilo_ieee()
    estilo = {"pb_tuba": "black", "pa_flautim": "0.5"}
    fig, eixos = plt.subplots(3, 1, figsize=(graficos.LARGURA_COLUNA_IN, 4.8), sharex=True)
    for chave, c in curvas.items():
        rot = ROTULOS[chave].split(" (")[0]
        eixos[0].semilogx(c["omega"], db(c["h_d"]), color=estilo[chave], label=f"{rot}: $H(e^{{j\\omega}})$")
        eixos[0].semilogx(c["omega"][::400], db(c["h_p"][::400]), "o", ms=2, mfc="none", mew=0.5,
                          color=estilo[chave], label=f"{rot}: $H'_a(jK\\tan(\\omega/2))$")
        eixos[1].loglog(c["omega"], np.abs(c["h_d"] - c["h_p"]) + 1e-20, color=estilo[chave], label=rot)
        om_v, dfa = c["dfase"]
        eixos[2].semilogx(om_v, np.abs(dfa) + 1e-16, color=estilo[chave], label=rot)
    eixos[0].set_ylim(-120, 5)
    eixos[0].set_ylabel("Módulo (dB)")
    eixos[0].legend(loc="lower left", frameon=False, fontsize=5.5)
    eixos[0].set_title("(a) Módulo", loc="left")
    eixos[1].set_ylabel(r"$|H(e^{j\omega}) - H'_a|$")
    eixos[1].set_ylim(1e-20, 1e-6)
    eixos[1].set_title("(b) Diferença complexa absoluta", loc="left")
    eixos[2].set_yscale("log")
    eixos[2].set_ylim(1e-14, 1e-4)
    eixos[2].set_ylabel("|Δ fase| (graus)")
    eixos[2].set_title("(c) Diferença de fase (onde |H| > −120 dB)", loc="left")
    eixos[2].set_xlabel(r"Frequência digital $\omega$ (rad/amostra)")
    eixos[2].set_xlim(1e-3, np.pi)
    topo = eixos[0].secondary_xaxis("top", functions=(lambda w: K * np.tan(np.clip(w, 1e-9, np.pi - 1e-9) / 2) / (2 * np.pi),
                                                      lambda F: 2 * np.arctan(np.pi * np.asarray(F) / fs)))
    topo.set_xlabel("Frequência analógica pré-distorcida F' (Hz)", fontsize=7)
    from matplotlib.ticker import FixedLocator, FixedFormatter
    topo.xaxis.set_major_locator(FixedLocator([10, 100, 1000, 10000, 100000]))
    topo.xaxis.set_major_formatter(FixedFormatter(["10", "100", "1 k", "10 k", "100 k"]))
    eixos[1].legend(loc="upper left", frameon=False, fontsize=6)
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e4_v1_exatidao")

    fig, eixos = plt.subplots(2, 2, figsize=(graficos.LARGURA_PAGINA_IN, 3.8))
    for lin, (chave, c) in enumerate(curvas.items()):
        esp = c["esp"]
        for col in (0, 1):
            ax = eixos[lin, col]
            y0, y1 = -110, 5
            if col == 0:
                fmax = 3000
                if c["tipo"] == "passa-baixas":
                    ax.fill_between([0, esp["f_p_hz"]], y0, -esp["a_p_db"], color="0.88", lw=0)
                    ax.fill_between([esp["f_st_hz"], fmax], -esp["a_s_db"], y1, color="0.88", lw=0)
                else:
                    ax.fill_between([esp["f_p_hz"], fmax], y0, -esp["a_p_db"], color="0.88", lw=0)
                    ax.fill_between([0, esp["f_st_hz"]], -esp["a_s_db"], y1, color="0.88", lw=0)
                m = c["f"] <= fmax
                ax.plot(c["f"][m], db(c["h_ana"][m]), color="0.5", ls="--", label=r"Analógico $|H_a(j2\pi f)|$")
                ax.plot(c["f"][m], db(c["h_dig"][m]), color="black", label=r"Digital $|H(e^{j2\pi f/f_s})|$")
                ax.set_xlim(0, fmax)
            else:
                m = c["f"] >= 20
                ax.semilogx(c["f"][m], db(c["h_ana"][m]), color="0.5", ls="--")
                ax.semilogx(c["f"][m], db(c["h_dig"][m]), color="black")
                graficos.eixo_frequencia_log(ax, 20, nyq)
                ax.text(0.98, 0.04 if c["tipo"] == "passa-altas" else 0.9, "analógico continua\nalém de $f_s/2$",
                        transform=ax.transAxes, ha="right", va="bottom" if c["tipo"] == "passa-altas" else "top",
                        fontsize=6)
            ax.set_ylim(y0, y1)
            ax.set_xlabel("Frequência física f (Hz)")
            ax.set_ylabel("Módulo (dB)")
            ax.set_title(f"({'abcd'[2 * lin + col]}) {ROTULOS[chave]}" + (" — até $f_s/2$" if col else ""), loc="left")
    eixos[0, 0].legend(loc="lower left", frameon=False, fontsize=6)
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e4_v2_especificacoes")

    fig, eixos = plt.subplots(2, 1, figsize=(graficos.LARGURA_COLUNA_IN, 3.2))
    for ax, (chave, c), letra in zip(eixos, curvas.items(), "ab"):
        ax.plot(c["f_pb"], c["tau_ana"], color="0.5", ls="--", label="Analógico $H_a$")
        ax.plot(c["f_pb"], c["tau_dig"], color="black", label="Digital (cascata)")
        if c["tipo"] == "passa-altas":
            ax.set_xscale("log")
            graficos.eixo_frequencia_log(ax, c["f_pb"][0], nyq)
        ax.set_xlabel("Frequência física f (Hz)")
        ax.set_ylabel("Atraso de grupo (ms)")
        ax.set_title(f"({letra}) {ROTULOS[chave]}: banda passante", loc="left")
        dif = float(np.max(np.abs(c["tau_dig"] - c["tau_ana"])))
        dif_txt = f"{dif * 1e3:.1f}".replace(".", ",")
        ax.text(0.45, 0.6, f"curvas praticamente coincidentes\n(diferença máxima de {dif_txt} µs)",
                transform=ax.transAxes, ha="center", va="top", fontsize=6)
    eixos[0].legend(loc="upper left", frameon=False, fontsize=6)
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e4_atraso_grupo")

    destino = io_audio.garantir_caminho_gravacao(config.DIR_INTERMEDIARIOS / "e4d_comparacao.json")
    destino.write_text(json.dumps({"gerado_em": datetime.now().isoformat(timespec="seconds"),
                                   "V1_atendida": ok_v1, "V2_atendida": ok_v2,
                                   "v1": df_v1.to_dict(orient="records"), "v2_bordas": df_v2.to_dict(orient="records"),
                                   "resumo": df_res.to_dict(orient="records")},
                                  indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    arquivos.append(destino)

    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade final: OK\n")
    pd.set_option("display.width", 250)
    print("V1:\n" + df_v1.to_string(index=False))
    print("\nV2 (bordas):\n" + df_v2.to_string(index=False))
    print("\nV2 (deformação):\n" + df_dif.to_string(index=False))
    print("\nResumo:\n" + df_res.T.to_string())
    print(f"\nV1 atendida: {ok_v1} | V2 atendida: {ok_v2}")
    print("\nArquivos gerados:")
    for q in arquivos:
        print("  ", Path(q).relative_to(config.RAIZ))
    return 0 if (ok_v1 and ok_v2) else 1


if __name__ == "__main__":
    sys.exit(main())
