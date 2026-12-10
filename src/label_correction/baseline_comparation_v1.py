from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.offsetbox import AnnotationBbox, HPacker, VPacker, TextArea

# ==========================================
# 1. DADOS + ESTILO
# ==========================================
labels_global = [
    "Accuracy", "Macro\nPrecision", "Macro\nRecall", "Macro\nF1",
    "Weighted\nPrecision", "Weighted\nRecall", "Weighted\nF1"
]
colors_global = ["#9A6B00", "#4C2575", "#4C2575", "#4C2575",
                 "#035E8E", "#035E8E", "#035E8E"]

labels_classes = [
    "Citação\nPrecision", "Citação\nRecall", "Citação\nF1",
    "Facto\nPrecision", "Facto\nRecall", "Facto\nF1",
    "Viés\nPrecision", "Viés\nRecall", "Viés\nF1"
]
colors_classes = ["#4C2575", "#4C2575", "#4C2575",
                  "#08665E", "#08665E", "#08665E",
                  "#9E1756", "#9E1756", "#9E1756"]

base_sem_global = [0.8800, 0.7900, 0.7500, 0.7600, 0.8700, 0.8800, 0.8700]
base_com_global = [0.8994, 0.8329, 0.7716, 0.7961, 0.8925, 0.8994, 0.8938]
mlp_com_global  = [0.8956, 0.8191, 0.7843, 0.8001, 0.8913, 0.8956, 0.8928]

base_sem_classes = [0.8800, 0.9000, 0.8900, 0.9100, 0.9400, 0.9200, 0.5900, 0.4000, 0.4800]
base_com_classes = [0.9403, 0.9065, 0.9231, 0.9089, 0.9560, 0.9319, 0.6496, 0.4524, 0.5333]
mlp_com_classes  = [0.9325, 0.8945, 0.9131, 0.9150, 0.9466, 0.9305, 0.6099, 0.5119, 0.5566]

ESTILOS = {
    "Baseline (Sem Correção)": dict(
        short="Base s/ corr.",
        color="#2563EB", color2="#93C5FD",
        fill_color="#3B82F6", text_color="#1D4ED8",
        ls="--", lw=1.9, marker="o", ms=3.8, alpha=0.14, zorder=20
    ),
    "Baseline (Com Correção)": dict(
        short="Base c/ corr.",
        color="#F59E0B",
        fill_color="#F59E0B", text_color="#EC6B09",
        ls="-", lw=1.9, marker="o", ms=3.8, alpha=0.14, zorder=6
    ),
    "BERTimbau + MLP (Com Correção)": dict(
        short="MLP c/ corr.",
        color="#10B981",
        fill_color="#10B981", text_color="#047857",
        ls="-", lw=1.9, marker="o", ms=3.8, alpha=0.14, zorder=4
    ),
}

ORDEM_CAMADAS = [
    "BERTimbau + MLP (Com Correção)",
    "Baseline (Com Correção)",
    "Baseline (Sem Correção)",
]
ORDEM_LEGENDA = [
    "Baseline (Sem Correção)",
    "Baseline (Com Correção)",
    "BERTimbau + MLP (Com Correção)",
]

# ==========================================
# AJUSTE FINO DOS EMPATES E MÍNIMOS
# Formato: indice_eixo: (d_ang, mult_r)
# d_ang: desvio angular (esquerda/direita). Positivo = direita.
# mult_r: desvio radial (cima/baixo). Positivo = mais para fora (cima).
# ==========================================
AJUSTE_EMPATE_GLOBAL = {
    0: (0, 0.32),  # Accuracy
    3: ( 0.00001, 0.27),  # Macro F1 (Mais para a direita e para cima)
    5: ( 0.25, 0.38),  # Weighted Recall (Em cima do ponto)
    6: ( 0.10, 0.30),  # Weighted F1
}

AJUSTE_EMPATE_CLASSES = {
    3: (-0.10, 0.24),  # Facto F1
    8: ( 0.30, 0.35),  # Viés F1 (Mais para a direita e para cima)
}

AJUSTE_MINIMO_CLASSES = {
    6: -0.25,          # Viés Precision (Mínimo mais para baixo)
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
    ax.tick_params(axis="x", pad=26)
    for tick_label, color in zip(ax.get_xticklabels(), label_colors):
        tick_label.set_color(color)
    span = 1.0 - y_min
    ax.set_ylim(y_min, 1.0 + span * 0.28)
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
    ax.fill(angles_c, vals_c, color=st["fill_color"], alpha=st["alpha"], zorder=st["zorder"] - 10)
    if "color2" in st:
        ax.plot(angles_c, vals_c, color=st["color2"], linestyle="-",
                linewidth=st["lw"], zorder=st["zorder"] - 1)
    ax.plot(angles_c, vals_c, color=st["color"], linestyle=st["ls"],
            linewidth=st["lw"], marker=st["marker"], markersize=st["ms"],
            label=nome, zorder=st["zorder"])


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
            handles.append(Line2D([0], [0], color=st["color"], ls=st["ls"], lw=st["lw"],
                                  marker=st["marker"], markersize=st["ms"]))
    return handles


def desenhar_empate_colorido(ax, ang, r_emp, vencedores):
    # Textos novamente maiores para serem legíveis
    linha_cima = TextArea("Empate", textprops=dict(color="#222222", fontsize=7.0, fontweight="bold"))
    sep_txt = " vs. " if len(vencedores) == 2 else " / "
    partes_baixo = [TextArea("(", textprops=dict(color="#222222", fontsize=6.5, fontweight="bold"))]
    for idx, m in enumerate(vencedores):
        if idx > 0:
            partes_baixo.append(TextArea(sep_txt, textprops=dict(color="#444444", fontsize=6.2, fontweight="bold")))
        partes_baixo.append(TextArea(ESTILOS[m]["short"],
                                     textprops=dict(color=ESTILOS[m]["text_color"], fontsize=6.5, fontweight="bold")))
    partes_baixo.append(TextArea(")", textprops=dict(color="#222222", fontsize=6.5, fontweight="bold")))
    
    linha_baixo = HPacker(children=partes_baixo, align="center", pad=0, sep=0)
    caixa = VPacker(children=[linha_cima, linha_baixo], align="center", pad=0, sep=1)
    
    # Caixa com padding ligeiramente maior e fundo sólido
    ab = AnnotationBbox(caixa, (ang, r_emp), xycoords="data", frameon=True,
                        bboxprops=dict(boxstyle="round,pad=0.2", fc="white", ec="#D1D5DB", lw=0.5, alpha=1.0),
                        zorder=15)
    ax.add_artist(ab)


def desenhar_maximo_e_minimo(ax, ang, vals_dict, span, y_min, bbox_style, i, ajustes_empate, ajustes_minimo=None):
    valores = {n: round(vals_dict[n], 2) for n in ORDEM_CAMADAS}
    max_val = max(valores.values())
    min_val = min(valores.values())
    vencedores = [n for n in ORDEM_CAMADAS if valores[n] == max_val]
    perdedores = [n for n in ORDEM_CAMADAS if valores[n] == min_val]

    # --- MÁXIMO ---
    v1 = vencedores[0]
    ax.text(ang, max_val + span * 0.08, f"{max_val:.2f}",
            color=ESTILOS[v1]["text_color"], fontsize=8.6, fontweight="bold",
            ha="center", va="center", bbox=bbox_style, zorder=10)
    
    if len(vencedores) > 1:
        d_ang, mult_r = ajustes_empate.get(i, (0.0, 0.25))
        desenhar_empate_colorido(ax, ang + d_ang, max_val + span * mult_r, vencedores)

    # --- MÍNIMO ---
    if min_val < max_val:
        # Puxa ajuste específico do eixo, se existir. Senão, usa o padrão.
        d_ang_min = ajustes_minimo.get(i, 0.05 if i % 2 == 0 else -0.05) if ajustes_minimo else (0.05 if i % 2 == 0 else -0.05)
        
        # Ajuste radial para o mínimo (padrão span * 0.14)
        # Se houver um ajuste de desvio radial específico, aplica-se (ou usa o valor padrão)
        pos_min = max(min_val - span * 0.14, y_min + span * 0.05)
        vmin = perdedores[0]
        
        ax.text(ang + d_ang_min, pos_min, f"{min_val:.2f}",
                color=ESTILOS[vmin]["text_color"], fontsize=8.2, fontweight="bold",
                ha="center", va="center", bbox=bbox_style, zorder=10)


# ==========================================
# 3. GERAR FIGURA
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.8), subplot_kw=dict(polar=True))
fig.patch.set_facecolor("white")

configs = [
    (ax1, labels_global, colors_global, {
        "Baseline (Sem Correção)": base_sem_global,
        "Baseline (Com Correção)": base_com_global,
        "BERTimbau + MLP (Com Correção)": mlp_com_global,
    }, "Métricas Globais", 0.65, [0.70, 0.80, 0.90, 1.00], AJUSTE_EMPATE_GLOBAL, None),
    
    (ax2, labels_classes, colors_classes, {
        "Baseline (Sem Correção)": base_sem_classes,
        "Baseline (Com Correção)": base_com_classes,
        "BERTimbau + MLP (Com Correção)": mlp_com_classes,
    }, "Métricas por Classe", 0.30, [0.40, 0.60, 0.80, 1.00], AJUSTE_EMPATE_CLASSES, AJUSTE_MINIMO_CLASSES),
]

bbox_style = dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88)

for ax, labels, l_colors, dados, subtitulo, y_min, y_ticks, ajustes_empate, ajustes_minimo in configs:
    angles, span = configurar_eixo_polar(ax, labels, l_colors, y_min, y_ticks, subtitulo)
    angles_c = angles + angles[:1]
    for nome in ORDEM_CAMADAS:
        desenhar_serie(ax, angles_c, dados[nome], nome)
    for i, ang in enumerate(angles):
        vals_dict = {n: dados[n][i] for n in ORDEM_CAMADAS}
        desenhar_maximo_e_minimo(ax, ang, vals_dict, span, y_min, bbox_style, i, ajustes_empate, ajustes_minimo)

fig.suptitle(
    "Impacto da Correção de Rótulos (Fase 2): Baseline (Sem vs. Com Correção) e BERTimbau + MLP",
    fontsize=15.5, fontweight="bold", color="#000000", y=0.99
)
fig.legend(
    criar_handles_legenda(ORDEM_LEGENDA), ORDEM_LEGENDA,
    handler_map={tuple: HandlerTuple(ndivide=1)},
    loc="upper center", ncol=3, frameon=True,
    facecolor="white", edgecolor="#E5E7EB", fontsize=10.5, bbox_to_anchor=(0.5, 0.935)
)
plt.tight_layout(rect=[0, 0, 1, 0.88])
Path("figs").mkdir(exist_ok=True)
plt.savefig("figs/comparacao_radial_label_correction.png", dpi=300, bbox_inches="tight")
