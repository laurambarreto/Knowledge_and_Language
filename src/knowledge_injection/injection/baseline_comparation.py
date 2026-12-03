from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.offsetbox import AnnotationBbox, HPacker, VPacker, TextArea

# ==========================================
# 1. DADOS DOS RELATÓRIOS DE CLASSIFICAÇÃO
# ==========================================
labels_global = [
    "Accuracy",
    "Macro\nPrecision",
    "Macro\nRecall",
    "Macro\nF1",
    "Weighted\nPrecision",
    "Weighted\nRecall",
    "Weighted\nF1"
]
colors_global = [
    "#9A6B00",
    "#4C2575", "#4C2575", "#4C2575",
    "#035E8E", "#035E8E", "#035E8E"
]

labels_classes = [
    "Citação\nPrecision", "Citação\nRecall", "Citação\nF1",
    "Facto\nPrecision",   "Facto\nRecall",   "Facto\nF1",
    "Viés\nPrecision",    "Viés\nRecall",    "Viés\nF1"
]
colors_classes = [
    "#4C2575", "#4C2575", "#4C2575",
    "#08665E", "#08665E", "#08665E",
    "#9E1756", "#9E1756", "#9E1756"
]

DADOS_GLOBAL = {
    "Baseline (Licenciatura)": [0.88, 0.79, 0.75, 0.76, 0.87, 0.88, 0.87],
    "BERTimbau + MLP (V7)":    [0.90, 0.82, 0.79, 0.81, 0.90, 0.90, 0.90],
    "BERTimbau + K-BERT":      [0.90, 0.83, 0.79, 0.81, 0.90, 0.90, 0.90],
    "GNN (GraphSAGE + V7)":    [0.8552, 0.7411, 0.7936, 0.7624, 0.8734, 0.8552, 0.8620],
}

DADOS_CLASSES = {
    "Baseline (Licenciatura)": [0.88, 0.90, 0.89, 0.91, 0.94, 0.92, 0.59, 0.40, 0.48],
    "BERTimbau + MLP (V7)":    [0.93, 0.93, 0.93, 0.93, 0.94, 0.94, 0.61, 0.51, 0.55],
    "BERTimbau + K-BERT":      [0.95, 0.88, 0.91, 0.92, 0.96, 0.94, 0.61, 0.53, 0.57],
    "GNN (GraphSAGE + V7)":    [0.8470, 0.9161, 0.8802, 0.9397, 0.8696, 0.9033, 0.4367, 0.5952, 0.5038],
}

ESTILOS = {
    "Baseline (Licenciatura)": dict(
        short="Base", color="#2563EB", color2="#93C5FD", fill_color="#DBEAFE", text_color="#1D4ED8",
        ls="--", lw=1.9, marker="o", ms=3.8, alpha=0.24, zorder=6
    ),
    "BERTimbau + MLP (V7)": dict(
        short="MLP", color="#10B981", fill_color="#A7F3D0", text_color="#047857",
        ls="-", lw=1.9, marker="o", ms=3.8, alpha=0.24, zorder=2
    ),
    "BERTimbau + K-BERT": dict(
        short="K-BERT", color="#F59E0B", fill_color="#FDE68A", text_color="#EC6B09",
        ls="-", lw=1.9, marker="o", ms=3.8, alpha=0.24, zorder=4
    ),
    "GNN (GraphSAGE + V7)": dict(
        short="GNN", color="#EC4899", fill_color="#FBCFE8", text_color="#F91675",
        ls="-", lw=1.9, marker="o", ms=3.8, alpha=0.24, zorder=8
    ),
}

# ==========================================
# AJUSTE DE POSIÇÕES DOS EMPATES
# Formato: indice_eixo: (d_ang, mult_r)
# ==========================================
AJUSTE_EMPATE_GLOBAL = {
    0: ( 0.00,  0.220),  # Accuracy (MLP vs. K-BERT)
    2: ( 0.04,  0.380),  # Macro Recall (MLP / K-BERT / GNN)
    3: ( 0.00,  0.270),  # Macro F1 (MLP vs. K-BERT)
    4: ( 0.00,  0.250),  # Weighted Precision (MLP vs. K-BERT)
    5: ( 0.16,  0.330),  # Weighted Recall (mais para cima, fora do 0.90)
    6: ( 0.09,  0.290),  # Weighted F1 (mais para cima, fora do 0.90)
}

AJUSTE_EMPATE_CLASSES = {
    5: ( 0.00,  0.195),  # Facto F1 (MLP vs. K-BERT)
    6: ( 0.28,  0.35),  # Viés Precision (mais para cima)
}

# ==========================================
# 2. FUNÇÕES AUXILIARES
# ==========================================
def configurar_eixo_polar(ax, labels, label_colors, y_min, y_ticks, title):
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.tick_params(axis="x", pad=24)

    for tick_label, color in zip(ax.get_xticklabels(), label_colors):
        tick_label.set_color(color)

    span = 1.0 - y_min
    ax.set_ylim(y_min, 1.0 + span * 0.25)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{t:.2f}" for t in y_ticks], fontsize=8, color="#666666")
    ax.set_rlabel_position(180 / num_vars)

    ax.yaxis.grid(True, linestyle="--", linewidth=0.3, alpha=0.55, color="#333333")
    ax.xaxis.grid(True, linestyle="-", linewidth=0.3, alpha=0.65, color="#111111")
    ax.spines["polar"].set_color("#222222")
    ax.spines["polar"].set_linewidth(0.3)
    ax.set_title(title, size=12, fontweight="bold", pad=30, color="#000000")

    return angles, span


def desenhar_serie(ax, angles_c, vals, nome):
    st = ESTILOS[nome]
    vals_c = vals + vals[:1]
    if st["alpha"] > 0:
        ax.fill(angles_c, vals_c, color=st["fill_color"], alpha=st["alpha"], zorder=st["zorder"] - 1)

    if "color2" in st:
        ax.plot(
            angles_c, vals_c,
            color=st["color2"], linestyle="-", linewidth=st["lw"],
            zorder=st["zorder"] - 0.1
        )

    ax.plot(
        angles_c, vals_c,
        color=st["color"], linestyle=st["ls"], linewidth=st["lw"],
        marker=st["marker"], markersize=st["ms"],
        label=nome, zorder=st["zorder"]
    )


def criar_handles_legenda(nomes):
    handles = []
    for nome in nomes:
        st = ESTILOS[nome]
        if "color2" in st:
            h_fundo = Line2D([0], [0], color=st["color2"], ls="-", lw=st["lw"])
            h_topo  = Line2D([0], [0], color=st["color"], ls=st["ls"], lw=st["lw"],
                             marker=st["marker"], markersize=st["ms"])
            handles.append((h_fundo, h_topo))
        else:
            handles.append(
                Line2D([0], [0], color=st["color"], ls=st["ls"], lw=st["lw"],
                       marker=st["marker"], markersize=st["ms"])
            )
    return handles


def desenhar_empate_colorido(ax, ang, r_emp, vencedores):
    """Escreve 'Empate' em cima e os modelos empatados em baixo, cada um na sua cor."""
    linha_cima = TextArea("Empate", textprops=dict(color="#222222", fontsize=7.0, fontweight="bold"))

    sep_txt = " vs. " if len(vencedores) == 2 else " / "
    partes_baixo = [TextArea("(", textprops=dict(color="#222222", fontsize=6.6, fontweight="bold"))]
    for idx, m in enumerate(vencedores):
        if idx > 0:
            partes_baixo.append(TextArea(sep_txt, textprops=dict(color="#444444", fontsize=6.4, fontweight="bold")))
        partes_baixo.append(
            TextArea(ESTILOS[m]["short"], textprops=dict(color=ESTILOS[m]["text_color"], fontsize=6.6, fontweight="bold"))
        )
    partes_baixo.append(TextArea(")", textprops=dict(color="#222222", fontsize=6.6, fontweight="bold")))

    linha_baixo = HPacker(children=partes_baixo, align="center", pad=0, sep=0)
    caixa = VPacker(children=[linha_cima, linha_baixo], align="center", pad=0, sep=1)
    ab = AnnotationBbox(
        caixa, (ang, r_emp), xycoords="data",
        frameon=True,
        bboxprops=dict(boxstyle="round,pad=0.20", fc="white", ec="none", alpha=0.90),
        zorder=12
    )
    ax.add_artist(ab)


def desenhar_maximo_e_empate(ax, ang, max_val, span, modelos_nomes, dados, i, bbox_style, ajustes_empate=None):
    valores_round = {n: round(dados[n][i], 2) for n in modelos_nomes}
    max_val_round = max(valores_round.values())
    vencedores = [n for n in modelos_nomes if valores_round[n] == max_val_round]

    r_val = max_val + span * 0.085
    v1 = vencedores[0]
    ax.text(
        ang, r_val, f"{max_val_round:.2f}",
        color=ESTILOS[v1]["text_color"], fontsize=8.6,
        fontweight="bold", ha="center", va="center", bbox=bbox_style, zorder=10
    )

    if len(vencedores) > 1:
        d_ang, mult_r = (ajustes_empate or {}).get(i, (0.0, 0.220))
        desenhar_empate_colorido(ax, ang + d_ang, max_val + span * mult_r, vencedores)

# ==========================================
# 3. GERAR APENAS O GRÁFICO GLOBAL
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.8), subplot_kw=dict(polar=True))
fig.patch.set_facecolor("white")

ordem_camadas = [
    "GNN (GraphSAGE + V7)",
    "Baseline (Licenciatura)",
    "BERTimbau + K-BERT",
    "BERTimbau + MLP (V7)",
]
ordem_prioridade = [
    "BERTimbau + MLP (V7)",
    "BERTimbau + K-BERT",
    "GNN (GraphSAGE + V7)",
    "Baseline (Licenciatura)",
]
ordem_legenda = [
    "Baseline (Licenciatura)",
    "BERTimbau + MLP (V7)",
    "BERTimbau + K-BERT",
    "GNN (GraphSAGE + V7)",
]

configs = [
    (ax1, labels_global,  colors_global,  DADOS_GLOBAL,  AJUSTE_EMPATE_GLOBAL,  "Métricas Globais",    0.65, [0.70, 0.80, 0.90, 1.00]),
    (ax2, labels_classes, colors_classes, DADOS_CLASSES, AJUSTE_EMPATE_CLASSES, "Métricas por Classe", 0.30, [0.40, 0.60, 0.80, 1.00]),
]
bbox_style = dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88)

for ax, labels, l_colors, dados, ajustes_empate, subtitulo, y_min, y_ticks in configs:
    angles, span = configurar_eixo_polar(ax, labels, l_colors, y_min, y_ticks, subtitulo)
    angles_c = angles + angles[:1]

    for nome in ordem_camadas:
        desenhar_serie(ax, angles_c, dados[nome], nome)

    offset_min = span * 0.085

    for i, ang in enumerate(angles):
        max_val = max(dados[n][i] for n in ordem_camadas)
        min_nome = min(ordem_camadas, key=lambda n: dados[n][i])
        min_val  = dados[min_nome][i]

        desenhar_maximo_e_empate(
            ax, ang, max_val, span, ordem_prioridade, dados, i, bbox_style, ajustes_empate
        )

        pos_min = max(min_val - offset_min, y_min + span * 0.04)
        ax.text(
            ang, pos_min, f"{min_val:.2f}",
            color=ESTILOS[min_nome]["text_color"], fontsize=8.2,
            fontweight="bold", ha="center", va="center", bbox=bbox_style, zorder=10
        )

fig.suptitle(
    "Comparação Global de Desempenho — Baseline vs. MLP, K-BERT e GNN",
    fontsize=15.5, fontweight="bold", color="#000000", y=0.99
)

fig.legend(
    criar_handles_legenda(ordem_legenda), ordem_legenda,
    handler_map={tuple: HandlerTuple(ndivide=1)},
    loc="upper center", ncol=4, frameon=True,
    facecolor="white", edgecolor="#E5E7EB", fontsize=10.5, bbox_to_anchor=(0.5, 0.935)
)

plt.tight_layout(rect=[0, 0, 1, 0.88])
saida = Path(__file__).resolve().parent / "comparacao_radial_todos_modelos.png"
plt.savefig(saida, dpi=300, bbox_inches="tight")
plt.close(fig)