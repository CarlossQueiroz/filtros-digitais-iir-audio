"""Exportação de tabelas: CSV (fonte de dados do artigo) e Markdown (relatórios)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config
from .io_audio import garantir_caminho_gravacao


def salvar_tabela_csv(df: pd.DataFrame, nome: str, destino: Path | None = None) -> Path:
    """Grava a tabela em dados/tabelas/<nome>.csv (UTF-8, ponto decimal)."""
    destino = Path(destino) if destino is not None else config.DIR_TABELAS
    destino.mkdir(parents=True, exist_ok=True)
    caminho = garantir_caminho_gravacao(destino / f"{nome}.csv")
    df.to_csv(caminho, index=False, encoding="utf-8")
    return caminho


def para_markdown(df: pd.DataFrame) -> str:
    """Tabela Markdown simples (sem dependência do pacote 'tabulate')."""
    colunas = [str(c) for c in df.columns]
    linhas = ["| " + " | ".join(colunas) + " |", "|" + "---|" * len(colunas)]
    for _, linha in df.iterrows():
        linhas.append("| " + " | ".join(str(v) for v in linha.values) + " |")
    return "\n".join(linhas)
