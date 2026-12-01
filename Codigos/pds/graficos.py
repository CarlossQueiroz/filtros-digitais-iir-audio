"""Estilo gráfico padronizado para figuras do artigo IEEE.

Largura de uma coluna IEEE ~ 3,5 in (88,9 mm); largura de página ~ 7,16 in
(181,9 mm). Fonte serifada de 8 pt, compatível com o corpo do template.
Cada figura é salva em PNG (300 dpi) e PDF (vetorial).

Idioma do artigo: português do Brasil, portanto os números dos eixos usam
VÍRGULA decimal. A troca é feita por um formatador próprio, e não pela
configuração regional (locale) do sistema operacional, para que o
resultado seja o mesmo em qualquer máquina (reprodutibilidade).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # geração de arquivos, sem janela
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

from . import config  # noqa: E402
from .io_audio import garantir_caminho_gravacao  # noqa: E402

LARGURA_COLUNA_IN = 3.5
LARGURA_PAGINA_IN = 7.16


def configurar_estilo_ieee() -> None:
    """Aplica parâmetros globais do matplotlib para figuras no padrão IEEE."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.6,
            "lines.linewidth": 0.6,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.5,
            "axes.grid": True,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,  # fontes TrueType embutidas no PDF
        }
    )


class FormatadorVirgula(ScalarFormatter):
    """Formatador de eixo linear que escreve os números com vírgula decimal.

    Herda toda a lógica do ScalarFormatter (escolha de casas decimais,
    deslocamento e notação científica) e só troca o separador '.' por ','.
    """

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")

    def get_offset(self):
        return super().get_offset().replace(".", ",")


def aplicar_virgula_decimal(fig) -> None:
    """Aplica o FormatadorVirgula a todos os eixos lineares da figura.

    Eixos logarítmicos mantêm o formatador próprio (potências de 10), e eixos
    com rótulos fixos definidos pelo script (FixedFormatter, ex.: nomes de
    faixas) não são alterados: só o formatador numérico padrão é trocado.
    """
    for eixo in fig.axes:
        for ax_, escala in ((eixo.xaxis, eixo.get_xscale()), (eixo.yaxis, eixo.get_yscale())):
            if escala == "linear" and type(ax_.get_major_formatter()) is ScalarFormatter:
                ax_.set_major_formatter(FormatadorVirgula())


def eixo_frequencia_log(eixo, f_min: float = 20.0, f_max: float = 24000.0,
                        vertical: bool = False) -> None:
    """Eixo de frequência logarítmico com marcas legíveis (20, 50, 100 … 20 k).

    Os rótulos usam 'k' para milhares (ex.: '2 k' = 2000 Hz), evitando a
    notação 10^n, menos legível para leitores de áudio.
    """
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

    marcas = [m for m in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
              if f_min <= m <= f_max]
    rotulos = [f"{m // 1000} k" if m >= 1000 else str(m) for m in marcas]
    ax = eixo.yaxis if vertical else eixo.xaxis
    (eixo.set_yscale if vertical else eixo.set_xscale)("log")
    (eixo.set_ylim if vertical else eixo.set_xlim)(f_min, f_max)
    ax.set_major_locator(FixedLocator(marcas))
    ax.set_major_formatter(FixedFormatter(rotulos))
    ax.set_minor_locator(NullLocator())


def salvar_figura(fig, nome: str, destino: Path | None = None) -> list[Path]:
    """Salva a figura como <nome>.png e <nome>.pdf em figuras/ (ou destino).

    A vírgula decimal é aplicada aqui, de modo que toda figura do projeto
    siga a mesma convenção sem depender de cada script.
    """
    aplicar_virgula_decimal(fig)
    destino = Path(destino) if destino is not None else config.DIR_FIGURAS
    destino.mkdir(parents=True, exist_ok=True)
    salvos = []
    for ext in ("png", "pdf"):
        caminho = garantir_caminho_gravacao(destino / f"{nome}.{ext}")
        fig.savefig(caminho)
        salvos.append(caminho)
    plt.close(fig)
    return salvos
