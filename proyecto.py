import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from CoolProp.CoolProp import PropsSI

st.set_page_config(
    page_title="Ciclo combinado Brayton–Rankine",
    page_icon="🔥",
    layout="wide",
)

AIRE, AGUA = "Air", "Water"
TOL = 2.0  # criterio de validación (%)
P_CRIT_AGUA = PropsSI("Pcrit", AGUA) / 1e3  # kPa


# ============================================================================
# 1. PROPIEDADES TERMODINÁMICAS  (kPa, K, kJ/kg, kJ/kg·K)
# ============================================================================
def prop(salida, n1, v1, n2, v2, fluido):
    """PropsSI en kPa, K, kJ/kg y kJ/(kg·K)."""
    a_SI = {"P": 1e3, "H": 1e3, "S": 1e3, "T": 1, "Q": 1}
    de_SI = {"P": 1e-3, "H": 1e-3, "S": 1e-3, "T": 1, "Q": 1, "D": 1}
    return PropsSI(salida, n1, v1 * a_SI[n1], n2, v2 * a_SI[n2], fluido) * de_SI[salida]


class ErrorModelo(ValueError):
    """Combinación de parámetros físicamente inconsistente."""


# ============================================================================
# 2. MODELO DEL CICLO COMBINADO  (ec. 19–32 del anteproyecto)
# ============================================================================
@st.cache_data(show_spinner=False)
def ciclo_combinado(
    T1, P1, rp, T3, eta_c=1.0, eta_tg=1.0,           # Brayton
    T5=None,                                         # HRSG (salida de gases)
    P_cond=10.0, P_cald=7000.0, T8=773.15,           # Rankine
    eta_b=1.0, eta_tv=1.0,
    P_rh=None, T_rh=None, rh_en_combustor=True,      # recalentamiento opcional
    m_g=None, m_v=None,                              # escala (uno, otro o ninguno)
):
    """Presiones en kPa, temperaturas en K."""
    # ---------- Validaciones de entrada ----------
    if P_rh is not None and not (P_cond < P_rh < P_cald):
        raise ErrorModelo("Debe cumplirse P_condensador < P_recalentamiento < P_caldera.")
    if P_cald < P_CRIT_AGUA:
        Tsat = prop("T", "P", P_cald, "Q", 1, AGUA)
        if T8 <= Tsat + 0.5:
            raise ErrorModelo(
                f"El vapor principal debe estar sobrecalentado: a {P_cald/1000:.1f} MPa "
                f"la temperatura de saturación es {Tsat-273.15:.1f} °C. Suba T₈."
            )
    if P_rh is not None and P_rh < P_CRIT_AGUA:
        Tsat_rh = prop("T", "P", P_rh, "Q", 1, AGUA)
        if T_rh <= Tsat_rh + 0.5:
            raise ErrorModelo(
                f"El vapor recalentado debe estar sobrecalentado: a {P_rh/1000:.2f} MPa "
                f"la temperatura de saturación es {Tsat_rh-273.15:.1f} °C. Suba T recalentamiento."
            )

    # ---------- Brayton (ec. 19–21) ----------
    P2 = rp * P1
    h1 = prop("H", "T", T1, "P", P1, AIRE); s1 = prop("S", "T", T1, "P", P1, AIRE)
    h2s = prop("H", "P", P2, "S", s1, AIRE)
    h2 = h1 + (h2s - h1) / eta_c
    T2 = prop("T", "P", P2, "H", h2, AIRE); s2 = prop("S", "P", P2, "H", h2, AIRE)
    h3 = prop("H", "T", T3, "P", P2, AIRE); s3 = prop("S", "T", T3, "P", P2, AIRE)
    if h3 <= h2:
        raise ErrorModelo(
            f"T₃ ({T3:.0f} K) debe ser mayor que la temperatura de salida del compresor "
            f"T₂ ({T2:.0f} K). Suba T₃ o reduzca la relación de presiones."
        )
    h4s = prop("H", "P", P1, "S", s3, AIRE)
    h4 = h3 - eta_tg * (h3 - h4s)
    T4 = prop("T", "P", P1, "H", h4, AIRE); s4 = prop("S", "P", P1, "H", h4, AIRE)
    h5 = prop("H", "T", T5, "P", P1, AIRE); s5 = prop("S", "T", T5, "P", P1, AIRE)
    if h4 <= h5:
        raise ErrorModelo(
            f"Los gases salen de la turbina a T₄ = {T4:.0f} K y no pueden enfriarse hasta "
            f"T₅ = {T5:.0f} K en el HRSG. Baje T₅ o suba T₃."
        )
    if h5 <= h1:
        raise ErrorModelo("T₅ debe ser mayor que la temperatura de entrada al compresor T₁.")

    w_c, w_tg, q_in_B = h2 - h1, h3 - h4, h3 - h2
    w_B = w_tg - w_c
    eta_B = w_B / q_in_B

    # ---------- Rankine (ec. 22–24) ----------
    h6 = prop("H", "P", P_cond, "Q", 0, AGUA); s6 = prop("S", "P", P_cond, "Q", 0, AGUA)
    T6 = prop("T", "P", P_cond, "Q", 0, AGUA)
    hg6 = prop("H", "P", P_cond, "Q", 1, AGUA)
    v6 = 1 / prop("D", "P", P_cond, "Q", 0, AGUA)
    w_b = v6 * (P_cald - P_cond) / eta_b
    h7 = h6 + w_b
    T7 = prop("T", "P", P_cald, "H", h7, AGUA); s7 = prop("S", "P", P_cald, "H", h7, AGUA)
    h8 = prop("H", "T", T8, "P", P_cald, AGUA); s8 = prop("S", "T", T8, "P", P_cald, AGUA)

    extra = {}
    if P_rh is None:                                   # Rankine simple
        h9s = prop("H", "P", P_cond, "S", s8, AGUA)
        h9 = h8 - eta_tv * (h8 - h9s)
        w_tv, q_rh = h8 - h9, 0.0
    else:                                              # con recalentamiento
        h_ap_s = prop("H", "P", P_rh, "S", s8, AGUA)
        h_ap = h8 - eta_tv * (h8 - h_ap_s)             # salida turbina AP
        h_rh = prop("H", "T", T_rh, "P", P_rh, AGUA)   # salida recalentador
        s_rh = prop("S", "T", T_rh, "P", P_rh, AGUA)
        h9s = prop("H", "P", P_cond, "S", s_rh, AGUA)
        h9 = h_rh - eta_tv * (h_rh - h9s)
        w_tv = (h8 - h_ap) + (h_rh - h9)
        q_rh = h_rh - h_ap
        extra = {
            "8a": dict(fluido="Vapor (salida turb. AP)", P=P_rh, h=h_ap,
                       T=prop("T", "P", P_rh, "H", h_ap, AGUA),
                       s=prop("S", "P", P_rh, "H", h_ap, AGUA)),
            "8b": dict(fluido="Vapor (salida recalentador)", P=P_rh, h=h_rh, T=T_rh, s=s_rh),
        }
    T9 = prop("T", "P", P_cond, "H", h9, AGUA); s9 = prop("S", "P", P_cond, "H", h9, AGUA)
    x9 = (h9 - h6) / (hg6 - h6)        # >1 ⇒ vapor sobrecalentado

    q_in_R = (h8 - h7) + q_rh
    w_R = w_tv - w_b
    eta_R = w_R / q_in_R

    # ---------- Acople en el HRSG, modo A (ec. 26) ----------
    y = (h4 - h5) / (h8 - h7)
    if m_g is None:
        m_g = m_v / y if m_v is not None else 1.0
    m_v = y * m_g

    # ---------- Desempeño global (ec. 28–30) ----------
    W_neto = m_g * (w_B + y * w_R)
    Q_in = m_g * (q_in_B + (y * q_rh if rh_en_combustor else 0.0))
    eta_cc = W_neto / Q_in

    # ---------- Potencias y calores (kW) ----------
    pot = dict(
        W_comp=m_g * w_c, W_tg=m_g * w_tg, W_B=m_g * w_B, Q_comb=m_g * q_in_B,
        W_bomba=m_v * w_b, W_tv=m_v * w_tv, W_R=m_v * w_R,
        Q_HRSG=m_v * (h8 - h7), Q_rh=m_v * q_rh, Q_cond=m_v * (h9 - h6),
        Q_escape=m_g * (h5 - h1),
    )
    Q_ext_total = pot["Q_comb"] + pot["Q_rh"]          # todo el calor externo
    err_rankine = pot["Q_HRSG"] + pot["Q_rh"] - pot["W_R"] - pot["Q_cond"]
    err_global = Q_ext_total - (pot["W_B"] + pot["W_R"]) - pot["Q_cond"] - pot["Q_escape"]

    # ---------- Pruebas adicionales (ec. 25, 31, 32) ----------
    err_HRSG = m_g * (h4 - h5) - m_v * (h8 - h7)
    eps = y * (h8 - h7) / (h4 - h1)
    eta_cc_31 = eta_B + eps * eta_R * (1 - eta_B)
    S_gen = m_g * (s5 - s4) + m_v * (s8 - s7)

    # ---------- Estados ----------
    E = {
        "1": dict(fluido="Aire (entrada compresor)", P=P1, T=T1, h=h1, s=s1),
        "2": dict(fluido="Aire (salida compresor)", P=P2, T=T2, h=h2, s=s2),
        "3": dict(fluido="Gases (entrada turbina)", P=P2, T=T3, h=h3, s=s3),
        "4": dict(fluido="Gases (salida turbina)", P=P1, T=T4, h=h4, s=s4),
        "5": dict(fluido="Gases (salida HRSG)", P=P1, T=T5, h=h5, s=s5),
        "6": dict(fluido="Agua (líquido sat.)", P=P_cond, T=T6, h=h6, s=s6),
        "7": dict(fluido="Agua (salida bomba)", P=P_cald, T=T7, h=h7, s=s7),
        "8": dict(fluido="Vapor (salida HRSG)", P=P_cald, T=T8, h=h8, s=s8),
        **extra,
        "9": dict(fluido="Vapor (salida turbina)", P=P_cond, T=T9, h=h9, s=s9),
    }
    estados = pd.DataFrame(
        [[k, v["fluido"], v["P"], v["T"], v["T"] - 273.15, v["h"], v["s"]] for k, v in E.items()],
        columns=["Estado", "Descripción", "P (kPa)", "T (K)", "T (°C)", "h (kJ/kg)", "s (kJ/kg·K)"],
    )

    return dict(
        E=E, estados=estados, pot=pot, T4=T4, w_c=w_c, w_tg=w_tg, q_in_B=q_in_B, w_B=w_B,
        eta_B=eta_B, w_b=w_b, w_tv=w_tv, q_rh=q_rh, q_in_R=q_in_R, w_R=w_R, eta_R=eta_R,
        x9=x9, y=y, m_g=m_g, m_v=m_v, W_neto=W_neto, Q_in=Q_in, Q_ext_total=Q_ext_total,
        eta_cc=eta_cc, err_HRSG=err_HRSG, err_rankine=err_rankine, err_global=err_global,
        eps=eps, eta_cc_31=eta_cc_31, S_gen=S_gen, con_rh=P_rh is not None,
        eta_c=eta_c, eta_tg=eta_tg, eta_b=eta_b, eta_tv=eta_tv,
        aplica_31=(P_rh is None or not rh_en_combustor),
    )


# ============================================================================
# 3. GRÁFICOS T–s
# ============================================================================
@st.cache_data(show_spinner=False)
def domo_agua():
    Tcrit = PropsSI("Tcrit", AGUA)
    T = np.linspace(274.0, Tcrit - 0.05, 160)
    sf = [PropsSI("S", "T", t, "Q", 0, AGUA) / 1e3 for t in T]
    sg = [PropsSI("S", "T", t, "Q", 1, AGUA) / 1e3 for t in T]
    return np.array(sf + sg[::-1]), np.append(T, T[::-1])


def _isobara(fig, fluido, P, ha, hb, nombre, color, dash="solid", n=60):
    hs = np.linspace(ha, hb, n)
    T = [prop("T", "P", P, "H", h, fluido) for h in hs]
    s = [prop("S", "P", P, "H", h, fluido) for h in hs]
    fig.add_trace(go.Scatter(
        x=s, y=T, mode="lines", name=nombre,
        line=dict(color=color, width=3, dash=dash),
        hovertemplate="s = %{x:.3f} kJ/kg·K<br>T = %{y:.1f} K<extra>" + nombre + "</extra>"))


def _recta(fig, a, b, nombre, color, real):
    """Proceso adiabático entre dos estados (discontinuo si hay irreversibilidad)."""
    fig.add_trace(go.Scatter(
        x=[a["s"], b["s"]], y=[a["T"], b["T"]], mode="lines", name=nombre,
        line=dict(color=color, width=3, dash="dash" if real else "solid"),
        hovertemplate="s = %{x:.3f} kJ/kg·K<br>T = %{y:.1f} K<extra>" + nombre + "</extra>"))


def _puntos(fig, E, pos):
    ids = list(pos.keys())
    fig.add_trace(go.Scatter(
        x=[E[i]["s"] for i in ids], y=[E[i]["T"] for i in ids],
        mode="markers+text", text=ids, textposition=[pos[i] for i in ids],
        textfont=dict(size=15), showlegend=False,
        marker=dict(size=10, color="#F5F5F5", line=dict(color="#444", width=2)),
        customdata=[[E[i]["P"], E[i]["h"]] for i in ids],
        hovertemplate=("Estado %{text}<br>T = %{y:.1f} K<br>s = %{x:.3f} kJ/kg·K"
                       "<br>P = %{customdata[0]:.0f} kPa<br>h = %{customdata[1]:.1f} kJ/kg"
                       "<extra></extra>")))


def _layout(fig, titulo):
    fig.update_layout(
        title=titulo, height=560, margin=dict(l=10, r=10, t=60, b=10),
        xaxis_title="s  (kJ/kg·K)", yaxis_title="T  (K)",
        legend=dict(orientation="h", yanchor="top", y=-0.15, x=0),
        hovermode="closest")
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,.25)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,.25)")
    return fig


def figura_brayton(r):
    E = r["E"]
    fig = go.Figure()
    _recta(fig, E["1"], E["2"], "1→2 Compresor", "#1f77b4", r["eta_c"] < 1)
    _isobara(fig, AIRE, E["2"]["P"], E["2"]["h"], E["3"]["h"], "2→3 Cámara de combustión", "#d62728")
    _recta(fig, E["3"], E["4"], "3→4 Turbina de gas", "#ff7f0e", r["eta_tg"] < 1)
    _isobara(fig, AIRE, E["4"]["P"], E["4"]["h"], E["5"]["h"], "4→5 Calor cedido en el HRSG", "#2ca02c")
    _isobara(fig, AIRE, E["5"]["P"], E["5"]["h"], E["1"]["h"], "5→1 Escape a la atmósfera",
             "#888888", dash="dot")
    _puntos(fig, E, {"1": "bottom center", "2": "top left", "3": "top center",
                     "4": "middle right", "5": "middle right"})
    return _layout(fig, "Ciclo Brayton (turbina de gas) · diagrama T–s")


def figura_rankine(r):
    E = r["E"]
    fig = go.Figure()
    sd, Td = domo_agua()
    fig.add_trace(go.Scatter(x=sd, y=Td, mode="lines", name="Domo de saturación",
                             line=dict(color="rgba(130,130,130,.8)", width=2, dash="dot"),
                             hoverinfo="skip"))
    _recta(fig, E["6"], E["7"], "6→7 Bomba", "#1f77b4", r["eta_b"] < 1)
    _isobara(fig, AGUA, E["7"]["P"], E["7"]["h"], E["8"]["h"], "7→8 Calentamiento en el HRSG", "#2ca02c")
    real_t = r["eta_tv"] < 1
    if r["con_rh"]:
        _recta(fig, E["8"], E["8a"], "8→8a Turbina AP", "#ff7f0e", real_t)
        _isobara(fig, AGUA, E["8a"]["P"], E["8a"]["h"], E["8b"]["h"], "8a→8b Recalentamiento", "#d62728")
        _recta(fig, E["8b"], E["9"], "8b→9 Turbina BP", "#ff7f0e", real_t)
        pos = {"6": "bottom center", "7": "top left", "8": "top center", "8a": "middle right",
               "8b": "top center", "9": "bottom right"}
    else:
        _recta(fig, E["8"], E["9"], "8→9 Turbina de vapor", "#ff7f0e", real_t)
        pos = {"6": "bottom center", "7": "top left", "8": "top center", "9": "bottom right"}
    _isobara(fig, AGUA, E["9"]["P"], E["9"]["h"], E["6"]["h"], "9→6 Condensador", "#9467bd")
    _puntos(fig, E, pos)
    return _layout(fig, "Ciclo Rankine (vapor) · diagrama T–s")


def figura_potencias(r):
    p = r["pot"]
    fig = go.Figure(go.Bar(
        x=["Brayton", "Rankine", "Combinado"],
        y=[p["W_B"] / 1e3, p["W_R"] / 1e3, (p["W_B"] + p["W_R"]) / 1e3],
        marker_color=["#ff7f0e", "#1f77b4", "#2ca02c"],
        text=[f"{v/1e3:.2f}" for v in (p["W_B"], p["W_R"], p["W_B"] + p["W_R"])],
        textposition="outside"))
    fig.update_layout(title="Potencia neta de los ciclos", yaxis_title="MW", height=380,
                      margin=dict(l=10, r=10, t=60, b=10))
    fig.update_yaxes(gridcolor="rgba(128,128,128,.25)")
    return fig


def figura_energia(r):
    p = r["pot"]
    fig = go.Figure(go.Pie(
        labels=["Potencia neta", "Calor al condensador", "Calor en gases de escape"],
        values=[(p["W_B"] + p["W_R"]) / 1e3, p["Q_cond"] / 1e3, p["Q_escape"] / 1e3],
        hole=0.5, marker_colors=["#2ca02c", "#9467bd", "#888888"],
        texttemplate="%{label}<br>%{value:.2f} MW (%{percent})", sort=False))
    fig.update_layout(title="Destino de la energía suministrada", height=380, showlegend=False,
                      margin=dict(l=10, r=10, t=60, b=10))
    return fig


# ============================================================================
# 4. ENTRADAS: SOLO BARRAS DESLIZANTES
# ============================================================================
BASE = dict(                       # Ejercicio 10-108 (caso base de ambos notebooks)
    T1=310.0, P1=100.0, rp=12.0, T3=1400.0, eta_c=1.0, eta_tg=1.0,
    T5C=247.0,
    P_cond=10.0, P_cald=12.5, T8C=500.0, eta_b=1.0, eta_tv=1.0,
    recal="Con recalentamiento", P_rh_store=2.5, T_rhC=550.0, rh_comb="Sí",
    modo="ṁ vapor", flujo_v=12.0, flujo_g=154.0,
)
EJ_10_9 = {**BASE, "T1": 300.0, "rp": 8.0, "T3": 1300.0, "eta_c": 0.80, "eta_tg": 0.85,
           "T5C": 176.85, "P_cond": 5.0, "P_cald": 7.0, "T8C": 500.0,
           "recal": "Sin recalentamiento", "modo": "1 kg/s de gas"}


def cargar(preset):
    for k, v in preset.items():
        st.session_state[k] = v
    st.session_state["nonce"] = st.session_state.get("nonce", 0) + 1


for k, v in BASE.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("nonce", 0)


def barra(etq, lo, hi, paso, clave, fmt):
    return st.slider(etq, float(lo), float(hi), step=float(paso), key=clave, format=fmt)


with st.sidebar:
    st.header("Parámetros de entrada")
    st.caption("Ajuste las barras; los resultados se actualizan al instante.")

    st.markdown("**Casos de referencia (Çengel)**")
    st.button("Ejemplo 10-9 (Rankine simple, procesos reales)", on_click=cargar,
              args=(EJ_10_9,), width="stretch")
    st.button("Ejercicio 10-108 (recalentamiento, ideal)", on_click=cargar,
              args=(BASE,), width="stretch")

    st.divider()
    st.subheader("🔥 Ciclo Brayton")
    T1 = barra("T₁ · entrada al compresor (K)", 250, 400, 1, "T1", "%.0f")
    P1 = barra("P₁ · presión de entrada (kPa)", 50, 300, 5, "P1", "%.0f")
    rp = barra("Relación de presiones rₚ (–)", 2, 40, 0.1, "rp", "%.1f")
    T3 = barra("T₃ · entrada a la turbina de gas (K)", 900, 2000, 10, "T3", "%.0f")
    eta_c = barra("η isentrópica del compresor (–)", 0.60, 1.00, 0.01, "eta_c", "%.2f")
    eta_tg = barra("η isentrópica de la turbina de gas (–)", 0.60, 1.00, 0.01, "eta_tg", "%.2f")

    st.subheader("♨️ HRSG")
    T5C = barra("T₅ · gases a la salida del HRSG (°C)", 60, 600, 0.05, "T5C", "%.2f")

    st.subheader("💧 Ciclo Rankine")
    P_cond = barra("P condensador (kPa)", 2, 100, 1, "P_cond", "%.0f")
    P_cald = barra("P caldera (MPa)", 2, 30, 0.5, "P_cald", "%.1f")
    T8C = barra("T₈ · vapor principal (°C)", 300, 800, 1, "T8C", "%.0f")
    eta_b = barra("η isentrópica de la bomba (–)", 0.60, 1.00, 0.01, "eta_b", "%.2f")
    eta_tv = barra("η isentrópica de la turbina de vapor (–)", 0.60, 1.00, 0.01, "eta_tv", "%.2f")

    recal = st.select_slider("Recalentamiento", ["Sin recalentamiento", "Con recalentamiento"],
                             key="recal")
    con_rh = recal.startswith("Con")
    P_rh = T_rhC = None
    rh_en_combustor = True
    if con_rh:
        # límites dinámicos: P_cond < P_rh < P_caldera
        lo = max(0.1, round(math.ceil((P_cond / 1000 + 0.05) * 10 - 1e-9) / 10, 1))
        hi = round(math.floor((P_cald - 0.1) * 10 + 1e-9) / 10, 1)
        val = min(max(float(st.session_state["P_rh_store"]), lo), hi)
        P_rh = st.slider("P recalentamiento (MPa)", lo, hi, value=val, step=0.1, format="%.1f",
                         key=f"P_rh|{lo}|{hi}|{st.session_state['nonce']}")
        st.session_state["P_rh_store"] = P_rh
        T_rhC = barra("T recalentamiento (°C)", 300, 800, 1, "T_rhC", "%.0f")
        comb = st.select_slider("¿Calor de recalentamiento cobrado al combustible?",
                                ["Sí", "No"], key="rh_comb")
        rh_en_combustor = comb == "Sí"

    st.subheader("⚖️ Base de cálculo")
    modo = st.select_slider("Fijar el caudal de…", ["ṁ vapor", "ṁ gas", "1 kg/s de gas"], key="modo")
    m_v = m_g = None
    if modo == "ṁ vapor":
        m_v = barra("ṁ vapor (kg/s)", 0.5, 200, 0.5, "flujo_v", "%.1f")
    elif modo == "ṁ gas":
        m_g = barra("ṁ gas / aire (kg/s)", 1, 1000, 1, "flujo_g", "%.0f")


# ============================================================================
# 5. CÁLCULO
# ============================================================================
st.title("🔥 Ciclo combinado Brayton–Rankine con HRSG")
st.caption("Proyecto final del curso de Termodinámica II realizado por Sebastián Chacón, Daniel Leiva y Valentina Velásquez\n\nIngeniería Mecánica - Universidad de Costa Rica\n\nII Semestre, 2026")


try:
    r = ciclo_combinado(
        T1=T1, P1=P1, rp=rp, T3=T3, eta_c=eta_c, eta_tg=eta_tg,
        T5=T5C + 273.15,
        P_cond=P_cond, P_cald=P_cald * 1000, T8=T8C + 273.15,
        eta_b=eta_b, eta_tv=eta_tv,
        P_rh=None if P_rh is None else P_rh * 1000,
        T_rh=None if T_rhC is None else T_rhC + 273.15,
        rh_en_combustor=rh_en_combustor, m_g=m_g, m_v=m_v,
    )
except ErrorModelo as e:
    st.error(f"**Combinación de parámetros no válida.** {e}")
    st.stop()
except Exception as e:  # errores de CoolProp fuera de rango
    st.error(f"**No fue posible completar el cálculo.** Ajuste las barras. Detalle: {e}")
    st.stop()

p = r["pot"]
W_total = p["W_B"] + p["W_R"]

c = st.columns(6)
c[0].metric("Eficiencia η_cc", f"{r['eta_cc']*100:.1f} %")
c[1].metric("Potencia neta", f"{W_total/1e3:.1f} MW")
c[2].metric("Calor suministrado", f"{r['Q_in']/1e3:.1f} MW")
c[3].metric("ṁ gas / aire", f"{r['m_g']:.1f} kg/s")
c[4].metric("ṁ vapor", f"{r['m_v']:.1f} kg/s")
c[5].metric("y = ṁv/ṁg", f"{r['y']:.1f}")

if r["x9"] > 1:
    st.info("A la salida de la turbina de vapor el agua está como vapor sobrecalentado "
            "(la calidad no está definida).")
elif r["x9"] < 0.85:
    st.warning(f"Calidad del vapor a la salida de la turbina x₉ = {r['x9']:.3f}: "
               "humedad alta, riesgo de erosión en los álabes (usualmente se exige x₉ ≳ 0.85–0.90).")
if r["eta_cc"] <= 0:
    st.warning("La potencia neta es no positiva con estos parámetros.")

tab_res, tab_ts, tab_est, tab_bal, tab_val = st.tabs(
    ["📊 Resultados", "📈 Diagramas T–s", "📋 Estados", "✅ Balances y pruebas", "🧪 Validación"]
)

# ------------------------------- Resultados ---------------------------------
st.markdown("Para las condiciones establecidas, se obtienen los siguientes resultados:")

with tab_res:
    st.subheader("Resumen del ciclo combinado")
    
    # --- CAMBIO 1 y 2: Unidades incluidas en la columna Resultado y redondeo a 3 decimales ---
    resumen_data = {
        "Indicador": [
            "Caudal de gas / aire", "Caudal de vapor", "Relación y = ṁv/ṁg",
            "Potencia neta Brayton", "Potencia neta Rankine", "Potencia neta combinada",
            "Calor suministrado por combustión", "Calor suministrado en recalentamiento",
            "Calor suministrado al combustible (base de η_cc)",
            "Calor rechazado en el condensador", "Calor residual en gases de escape",
            "Eficiencia térmica combinada η_cc",
        ],
        "Resultado": [
            f"{r['m_g']:.3f} kg/s",
            f"{r['m_v']:.3f} kg/s",
            f"{r['y']:.3f} kg vap/kg gas",
            f"{p['W_B']/1e3:.3f} MW",
            f"{p['W_R']/1e3:.3f} MW",
            f"{W_total/1e3:.3f} MW",
            f"{p['Q_comb']/1e3:.3f} MW",
            f"{p['Q_rh']/1e3:.3f} MW",
            f"{r['Q_in']/1e3:.3f} MW",
            f"{p['Q_cond']/1e3:.3f} MW",
            f"{p['Q_escape']/1e3:.3f} MW",
            f"{r['eta_cc']*100:.3f} %",
        ]
    }
    resumen = pd.DataFrame(resumen_data)
    st.dataframe(resumen, hide_index=True, width="stretch")

    g1, g2 = st.columns(2)
    g1.plotly_chart(figura_potencias(r), width="stretch")
    g2.plotly_chart(figura_energia(r), width="stretch")

    col_b, col_r = st.columns(2)
    with col_b:
        st.subheader("Ciclo Brayton")
        
        # --- CAMBIO 1 y 2 en tabla Brayton ---
        tb_data = {
            "Variable": ["Trabajo del compresor w_c", "Trabajo de la turbina de gas w_t,g",
                         "Calor en la cámara q_in,B", "Trabajo neto w_neto,B",
                         "Eficiencia η_B", "Potencia del compresor",
                         "Potencia de la turbina de gas", "Potencia neta Brayton"],
            "Resultado": [
                f"{r['w_c']:.3f} kJ/kg gas",
                f"{r['w_tg']:.3f} kJ/kg gas",
                f"{r['q_in_B']:.3f} kJ/kg gas",
                f"{r['w_B']:.3f} kJ/kg gas",
                f"{r['eta_B']*100:.3f} %",
                f"{p['W_comp']/1e3:.3f} MW",
                f"{p['W_tg']/1e3:.3f} MW",
                f"{p['W_B']/1e3:.3f} MW"
            ]
        }
        tb = pd.DataFrame(tb_data)
        st.dataframe(tb, hide_index=True, width="stretch")
        
    with col_r:
        st.subheader("Ciclo Rankine")
        
        # --- CAMBIO 1 y 2 en tabla Rankine ---
        tr_data = {
            "Variable": ["Trabajo de la bomba w_b", "Trabajo de la turbina de vapor w_t,v",
                         "Calor al vapor q_in,R", "Trabajo neto w_neto,R", "Eficiencia η_R",
                         "Potencia de la bomba", "Potencia de la turbina de vapor",
                         "Potencia neta Rankine", "Calor en el HRSG", "Calor de recalentamiento"],
            "Resultado": [
                f"{r['w_b']:.3f} kJ/kg vap",
                f"{r['w_tv']:.3f} kJ/kg vap",
                f"{r['q_in_R']:.3f} kJ/kg vap",
                f"{r['w_R']:.3f} kJ/kg vap",
                f"{r['eta_R']*100:.3f} %",
                f"{p['W_bomba']/1e3:.3f} MW",
                f"{p['W_tv']/1e3:.3f} MW",
                f"{p['W_R']/1e3:.3f} MW",
                f"{p['Q_HRSG']/1e3:.3f} MW",
                f"{p['Q_rh']/1e3:.3f} MW"
            ]
        }
        tr = pd.DataFrame(tr_data)
        st.dataframe(tr, hide_index=True, width="stretch")

# -------------------------------- Diagramas ---------------------------------
with tab_ts:

    st.markdown("Se presentan los siguientes gráficos donde: ")
    st.markdown("""
        - La línea discontinua de colores representa un proceso con irreversibilidades (η < 1)
        - Las líneas continuas de colores corresponden a un proeceso isentrópico
        - Los estados se encuentran numerados
        """)
   
    d1, d2 = st.columns(2)
    d1.plotly_chart(figura_brayton(r), width="stretch")
    d2.plotly_chart(figura_rankine(r), width="stretch")

# --------------------------------- Estados ----------------------------------
with tab_est:
    st.subheader("Tabla de estados termodinámicos")
    st.dataframe(r["estados"].round(3), hide_index=True, width="stretch")
    st.caption("CoolProp y las tablas del libro usan estados de referencia distintos para h y s; "
               "solo las diferencias son comparables entre ambas fuentes.")
    if r["x9"] <= 1:
        st.write(f"**Calidad del vapor a la salida de la turbina (estado 9):** x₉ = {r['x9']:.4f} "
                 f"→ fracción líquida = {(1 - r['x9']) * 100:.2f} %")
    else:
        st.write("**Estado 9:** vapor sobrecalentado (calidad no definida).")

# --------------------------------- Balances ---------------------------------
with tab_bal:
    # --- CAMBIO: Ecuaciones literales en lugar del texto gris ---
    st.markdown("Se verifica que el ciclo cumple con la primera y segunda ley de la termodinámica")
    
    col_eq1, col_eq2 = st.columns(2)
    with col_eq1:
        st.markdown("**Cierre del HRSG**")
        st.latex(r"\dot{m}_g(h_4 - h_5) = \dot{m}_v(h_8 - h_7)")
        
        st.markdown("**Balance global**")
        st.latex(r"\dot{Q}_{ext} = \dot{W}_{neto} + \dot{Q}_{cond} + \dot{Q}_{escape}")
        
    with col_eq2:
        st.markdown("**Balance del Rankine**")
        st.latex(r"\dot{Q}_{HRSG} + \dot{Q}_{rh} = \dot{W}_R + \dot{Q}_{cond}")
        
        st.markdown("**Generación de entropía en el HRSG**")
        st.latex(r"\dot{S}_{gen} = \dot{m}_g(s_5 - s_4) + \dot{m}_v(s_8 - s_7) \ge 0")

    st.divider() # Línea divisoria visual

    # --- Tabla de comprobación (con unidades incluidas y 3 decimales) ---
    st.markdown("### Comprobación numérica")
    filas = [
        ["Cierre del HRSG", f"{r['err_HRSG']:.3f} kW", "≈ 0", "Cumple" if abs(r["err_HRSG"]) < 1e-6 else "Revisar"],
        ["Balance del Rankine", f"{r['err_rankine']:.3f} kW", "≈ 0", "Cumple" if abs(r["err_rankine"]) < 1e-6 else "Revisar"],
        ["Balance global", f"{r['err_global']:.3f} kW", "≈ 0", "Cumple" if abs(r["err_global"]) < 1e-6 else "Revisar"],
        ["Generación de entropía en el HRSG", f"{r['S_gen']:.3f} kW/K", "≥ 0", "Cumple" if r["S_gen"] >= 0 else "NO cumple"],
    ]
    
    if r["aplica_31"]:
        d = abs(r["eta_cc"] - r["eta_cc_31"])
        filas.append(["|η_cc (ec. 30) − η_cc (ec. 31)|", f"{d:.3f} –", "≈ 0", "Cumple" if d < 1e-6 else "Revisar"])
        
    st.dataframe(pd.DataFrame(filas, columns=["Prueba", "Valor", "Criterio", "Estado"]),
                 hide_index=True, width="stretch")
                 
    if r["aplica_31"]:
        st.write(f"η_cc por ec. (30) = **{r['eta_cc']:.5f}**  |  por ec. (31) = **{r['eta_cc_31']:.5f}**  "
                 f"|  ε = {r['eps']:.4f}")
    else:
        st.caption("La ec. (31) no aplica: el recalentamiento recibe calor externo del combustible.")

# -------------------------------- Validación --------------------------------
with tab_val:
    st.subheader("Validación contra Çengel (9.ª ed.)")
    st.markdown("Esta pestaña se tiene especificamente para comparar las respuestas del libro con los resultados obtenidos en este programa para validar su funcionamiento.")

    def comparar(pares):
        out = []
        for desc, prog, libro in pares:
            err = abs(prog - libro) / abs(libro) * 100
            out.append([desc, prog, libro, err, "Cumple" if err <= TOL else "NO cumple"])
        return pd.DataFrame(out, columns=["Variable", "Programa", "Libro", "Error rel. (%)",
                                          f"Criterio ≤ {TOL} %"])

    p1 = ciclo_combinado(T1=300.0, P1=100.0, rp=8.0, T3=1300.0, eta_c=0.80, eta_tg=0.85,
                         T5=450.0, P_cond=5.0, P_cald=7000.0, T8=500 + 273.15)
    p2 = ciclo_combinado(T1=310.0, P1=100.0, rp=12.0, T3=1400.0, T5=247 + 273.15,
                         P_cond=10.0, P_cald=12500.0, T8=500 + 273.15, P_rh=2500.0,
                         T_rh=550 + 273.15, rh_en_combustor=True, m_v=12.0)
    v1 = comparar([("y = ṁv/ṁg", p1["y"], 0.131), ("η_cc", p1["eta_cc"], 0.487)])
    v2 = comparar([("ṁ aire (kg/s)", p2["m_g"], 154.0), ("Q̇_in (kW)", p2["Q_in"], 1.44e5),
                   ("η_cc", p2["eta_cc"], 0.591)])
    st.markdown("**Problema 1 · Ejemplo 10-9** (rₚ = 8, T₁ = 300 K, T₃ = 1300 K, ηc = 0.80, ηt,g = 0.85)")
    st.dataframe(v1.round(4), hide_index=True, width="stretch")
    st.markdown("**Problema 2 · Ejercicio 10-108** (rₚ = 12, T₁ = 310 K, T₃ = 1400 K, recalentamiento, ṁv = 12 kg/s)")
    st.dataframe(v2.round(4), hide_index=True, width="stretch")

    ok_libro = bool((pd.concat([v1, v2])["Error rel. (%)"] <= TOL).all())
    ok_extra = (abs(p1["err_HRSG"]) < 1e-6 and abs(p2["err_HRSG"]) < 1e-6
                and abs(p1["eta_cc"] - p1["eta_cc_31"]) < 1e-6
                and p1["S_gen"] >= 0 and p2["S_gen"] >= 0)
    (st.success if ok_libro and ok_extra else st.warning)(
        f"Criterio ≤ {TOL} % contra el libro: {'CUMPLE' if ok_libro else 'NO CUMPLE'} · "
        f"Pruebas adicionales (ec. 25, 31, 32): {'CUMPLEN' if ok_extra else 'NO CUMPLEN'} · "
        f"VEREDICTO: {'PROGRAMA VALIDADO' if ok_libro and ok_extra else 'REVISAR'}"
    )
