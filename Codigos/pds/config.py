"""Caminhos e constantes globais do projeto.

Este módulo NÃO guarda parâmetros de filtros: esses parâmetros só existem
depois de determinados pela análise experimental e ficam registrados, com
justificativa, em `dados/parametros/`.
"""

from pathlib import Path

# Raiz do projeto: .../Projeto_Filtros_Digitais (dois níveis acima de codigo/pds/)
RAIZ = Path(__file__).resolve().parents[2]

# --- Áudio ------------------------------------------------------------------
DIR_AUDIO_ORIGINAIS = RAIZ / "audio" / "originais"   # somente leitura
DIR_AUDIO_FILTRADOS = RAIZ / "audio" / "filtrados"   # saídas da Fase 6

# --- Dados, figuras e relatórios -------------------------------------------
DIR_DADOS = RAIZ / "dados"
DIR_PARAMETROS = DIR_DADOS / "parametros"        # JSON: decisões e registros
DIR_INTERMEDIARIOS = DIR_DADOS / "intermediarios"  # JSON/.npz entre etapas
DIR_TABELAS = DIR_DADOS / "tabelas"              # CSV das tabelas do artigo
DIR_FIGURAS = RAIZ / "figuras"
DIR_RELATORIOS = RAIZ / "relatorios"

# Registro das impressões digitais (SHA-256) dos áudios originais
ARQUIVO_INTEGRIDADE = DIR_PARAMETROS / "integridade_originais.json"

# --- Sinais do projeto ------------------------------------------------------
# Correspondência confirmada pelo usuário em 2026-11-24 (autorização da Fase 1).
# A condição de "referência" do Sinal 1 ainda NÃO está verificada: depende dos
# critérios C1–C6 da Fase 2 (PLANEJAMENTO_FASE0.md, Seção 5.3).
SINAIS = {
    "sinal1": {
        "arquivo": "Sinal1.wav",
        "rotulo": "Sinal 1",
        # "Tubo" no PROMPT = tuba (confirmado pelo usuário em 2026-11-24)
        "descricao": "Mistura tuba + flautim (candidato a referência)",
    },
    "sinal2": {
        "arquivo": "Sinal2.wav",
        "rotulo": "Sinal 2",
        "descricao": "Sinal 1 contaminado por ruído de fundo (segundo a especificação)",
    },
}


def caminho_original(chave: str) -> Path:
    """Caminho absoluto do arquivo original associado à chave ('sinal1'/'sinal2')."""
    return DIR_AUDIO_ORIGINAIS / SINAIS[chave]["arquivo"]
