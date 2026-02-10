# app.py
# ============================================================
# SNC-MACC (Curva de abatimiento para Soluciones Naturales del Clima)
# Prototipo v1 (Opción 1): 3 SNC desde un catálogo YAML
#
# ¿Qué hace este prototipo?
# - Carga un catálogo YAML con 3 SNC (fácil de ampliar a 20 después)
# - Calcula carbono anual y acumulado (lineal / sigmoidal / custom)
# - Permite múltiples líneas de CAPEX / OPEX / ingresos (año-a-año)
# - Incorpora ingresos por carbono con escenarios de precio (2027 + crecimiento)
# - Calcula VPN (con y sin ingreso por carbono) y costo marginal USD/tCO2e
# - Construye curva de abatimiento (MACC) + portafolio para cumplir meta acumulada
# - Modo automático y modo asistido (switch)
#
# Ejecutar:
#   streamlit run app.py
#
# Requisitos (requirements.txt mínimo):
#   streamlit
#   pandas
#   numpy
#   pyyaml
#   plotly
# ============================================================

from __future__ import annotations

import math
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

# -----------------------------
# Config UI
# -----------------------------
st.set_page_config(
    page_title="SNC-MACC | Curva de Abatimiento",
    page_icon="🌿",
    layout="wide",
)

st.title("🌿 SNC-MACC — Curva de abatimiento (Prototipo v1)")
st.caption(
    "Prototipo: catálogo YAML (3 SNC), carbono + finanzas año-a-año, escenarios de precio del carbono, MACC y portafolio."
)

# -----------------------------
# Utilidades YAML
# -----------------------------
def load_yaml_catalog(path: str) -> dict:
    """Carga YAML desde disco."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def safe_float(x, default=0.0) -> float:
    try:
        if x is None:
            return float(default)
        return float(x)
    except Exception:
        return float(default)

def years_range(start_year: int, end_year: int) -> List[int]:
    if end_year < start_year:
        return [start_year]
    return list(range(start_year, end_year + 1))

# -----------------------------
# Precio del carbono (escenarios)
# -----------------------------
def carbon_price_series(
    years: List[int],
    seed_year: int,
    seed_price: float,
    scenario: str,
    custom_series: Optional[Dict[int, float]] = None,
) -> pd.Series:
    """
    Retorna un precio de carbono por año.
    scenario:
      - "Constante"
      - "Bajo" (crece lento)
      - "Medio"
      - "Alto"
      - "Custom" (serie explícita)
    """
    years_sorted = sorted(years)

    if scenario == "Custom":
        if not custom_series:
            # Si el usuario no dio nada, cae a constante
            return pd.Series({y: seed_price for y in years_sorted})
        # Completa años faltantes con el último valor conocido
        out = {}
        last = seed_price
        for y in years_sorted:
            if y in custom_series:
                last = float(custom_series[y])
            out[y] = last
        return pd.Series(out)

    # Tasas simples (puedes calibrarlas luego)
    growth_map = {
        "Constante": 0.00,
        "Bajo": 0.03,
        "Medio": 0.07,
        "Alto": 0.12,
    }
    g = growth_map.get(scenario, 0.00)

    out = {}
    for y in years_sorted:
        if y < seed_year:
            # Antes del seed_year, mantenemos seed_price (simple)
            out[y] = seed_price
        else:
            t = y - seed_year
            out[y] = seed_price * ((1 + g) ** t)
    return pd.Series(out)

# -----------------------------
# Modelos de carbono
# -----------------------------
def carbon_annual_curve_per_ha(
    years: List[int],
    model_type: str,
    tco2e_ha_total: float,
    sigmoid_r: float = 0.18,
    sigmoid_t_mid: float = 8.0,
    custom_series_per_ha: Optional[Dict[int, float]] = None,
) -> pd.Series:
    """
    Devuelve captura anual (tCO2e/ha/año) que suma tco2e_ha_total al final.
    - lineal: reparto uniforme
    - sigmoid: distribuye según logística (acumulada) y toma diferenciales anuales
    - custom_series: el usuario da la captura anual por ha (se escala si no suma el total)
    """
    years_sorted = sorted(years)
    n = len(years_sorted)

    if n == 1:
        return pd.Series({years_sorted[0]: float(tco2e_ha_total)})

    model_type = (model_type or "lineal").strip().lower()

    if model_type in ["lineal", "linear"]:
        annual = float(tco2e_ha_total) / n
        return pd.Series({y: annual for y in years_sorted})

    if model_type in ["custom", "custom_series", "serie", "serie_custom"]:
        if not custom_series_per_ha:
            # Si no hay serie, cae a lineal
            annual = float(tco2e_ha_total) / n
            return pd.Series({y: annual for y in years_sorted})

        # Completa años faltantes con 0
        raw = np.array([float(custom_series_per_ha.get(y, 0.0)) for y in years_sorted], dtype=float)
        s = raw.sum()
        if s <= 0:
            annual = float(tco2e_ha_total) / n
            return pd.Series({y: annual for y in years_sorted})

        # Escala la serie para que sume exactamente tco2e_ha_total
        scaled = raw * (float(tco2e_ha_total) / s)
        return pd.Series({y: float(v) for y, v in zip(years_sorted, scaled)})

    # Sigmoide (logística) por defecto
    # Usamos una curva acumulada logística normalizada a [0,1] en los años,
    # luego tomamos la diferencia anual para obtener captura anual.
    # t_mid es el año (offset) donde la acumulación cruza 50%.
    # r controla "velocidad" de transición.
    r = float(sigmoid_r)
    t_mid = float(sigmoid_t_mid)

    # Convertimos años a índice 1..n
    t = np.arange(1, n + 1, dtype=float)

    # logística acumulada
    cum = 1 / (1 + np.exp(-r * (t - t_mid)))
    # normalizamos para que cum[0]=0 y cum[-1]=1
    cum_norm = (cum - cum.min()) / (cum.max() - cum.min() + 1e-12)

    # anual = diferencial de acumulado
    annual_frac = np.diff(np.r_[0.0, cum_norm])
    annual = annual_frac * float(tco2e_ha_total)

    return pd.Series({y: float(v) for y, v in zip(years_sorted, annual)})

def apply_carbon_adjustments(
    annual_tco2e: pd.Series,
    safeguard_pct: float,
    additionality_factor: float = 1.0,
    leakage_factor: float = 1.0,
    reversal_buffer_factor: float = 1.0,
) -> pd.Series:
    """
    Ajustes simples y transparentes.
    - safeguard_pct: descuento porcentual final (ej. 15% => multiplica por 0.85)
    - additionality_factor: [0..1]
    - leakage_factor: [0..1]
    - reversal_buffer_factor: [0..1]
    """
    m = 1.0
    m *= float(additionality_factor)
    m *= float(leakage_factor)
    m *= float(reversal_buffer_factor)
    m *= (1.0 - float(safeguard_pct) / 100.0)
    return annual_tco2e * m

# -----------------------------
# Finanzas (múltiples líneas año-a-año)
# -----------------------------
def build_cashflow_lines(
    years: List[int],
    lines: List[dict],
    carbon_revenue_series: Optional[pd.Series],
) -> pd.DataFrame:
    """
    Retorna DataFrame con columnas:
      - year
      - line_name
      - category
      - value_usd
    Convención:
      - costos negativos
      - ingresos positivos
    """
    records = []
    years_sorted = sorted(years)

    for ln in (lines or []):
        name = ln.get("nombre", "Línea")
        category = ln.get("categoria", "OTHER")
        ltype = (ln.get("tipo", "custom_series") or "custom_series").strip().lower()

        if ltype == "carbon_linked":
            # Se calcula automáticamente con la serie de ingresos por carbono
            if carbon_revenue_series is None:
                vals = {y: 0.0 for y in years_sorted}
            else:
                vals = {int(y): float(carbon_revenue_series.get(y, 0.0)) for y in years_sorted}

        elif ltype == "annual":
            v = safe_float(ln.get("valor_anual", 0.0))
            vals = {y: v for y in years_sorted}

        elif ltype == "one_time":
            # valores_por_anio debe existir (ej. {2027: -2500000})
            vby = ln.get("valores_por_anio", {}) or {}
            vals = {y: safe_float(vby.get(y, 0.0)) for y in years_sorted}

        else:
            # custom_series por defecto
            vby = ln.get("valores_por_anio", {}) or {}
            vals = {y: safe_float(vby.get(y, 0.0)) for y in years_sorted}

        for y in years_sorted:
            records.append(
                {
                    "year": int(y),
                    "line_name": str(name),
                    "category": str(category),
                    "value_usd": float(vals[y]),
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        df = pd.DataFrame({"year": years_sorted, "line_name": [], "category": [], "value_usd": []})
    return df

def npv_from_series(net_cf: pd.Series, discount_rate: float, start_year: int) -> float:
    """
    VPN clásico:
      NPV = Σ CF_t / (1+r)^(t-start)
    """
    r = float(discount_rate)
    npv = 0.0
    for y, cf in net_cf.items():
        t = int(y) - int(start_year)
        npv += float(cf) / ((1 + r) ** t)
    return float(npv)

# -----------------------------
# Proyecto SNC: cálculo completo
# -----------------------------
def compute_project(
    snc: dict,
    global_start_year: int,
    global_end_year: int,
    area_override: Optional[float],
    price_series: pd.Series,
    show_debug: bool = False,
) -> dict:
    """
    Calcula:
    - carbono anual neto (tCO2e/año)
    - carbono total neto
    - ingresos por carbono anual
    - flujos año-a-año (multi-línea)
    - VPN con y sin carbono
    - MAC (USD/tCO2e) usando VPN sin ingreso por carbono (costo puro)
    """
    pid = snc.get("id", "snc")
    name = snc.get("nombre", pid)

    # Horizonte: por ahora usamos el global para todos (simple para VP).
    # Luego puedes permitir horizon por SNC.
    start_year = int(global_start_year)
    end_year = int(global_end_year)
    years = years_range(start_year, end_year)

    # Área
    area_default = safe_float(snc.get("area_ha_default", 1000.0), 1000.0)
    area_ha = float(area_override) if area_override is not None else float(area_default)

    # ---- Carbono base
    carb = snc.get("carbono", {}) or {}
    model = carb.get("modelo", "sigmoid")
    tco2e_ha_total = safe_float(carb.get("tco2e_ha_total_default", 100.0), 100.0)

    # Parámetros sigmoide (opcionales)
    params = carb.get("parametros", {}) or {}
    sigmoid_r = safe_float(params.get("r", 0.18), 0.18)
    sigmoid_t_mid = safe_float(params.get("t_mid", 8.0), 8.0)

    # Serie custom por ha (opcional)
    custom_series_per_ha = carb.get("custom_series_per_ha", None)

    annual_per_ha = carbon_annual_curve_per_ha(
        years=years,
        model_type=model,
        tco2e_ha_total=tco2e_ha_total,
        sigmoid_r=sigmoid_r,
        sigmoid_t_mid=sigmoid_t_mid,
        custom_series_per_ha=custom_series_per_ha,
    )

    annual_total = annual_per_ha * area_ha

    # Ajustes (por ahora básicos y transparentes)
    safeguard_pct = safe_float(snc.get("salvaguardas_pct_default", 0.0), 0.0)
    additionality_factor = safe_float(snc.get("additionality_factor_default", 1.0), 1.0)
    leakage_factor = safe_float(snc.get("leakage_factor_default", 1.0), 1.0)
    reversal_buffer_factor = safe_float(snc.get("reversal_buffer_factor_default", 1.0), 1.0)

    annual_net = apply_carbon_adjustments(
        annual_tco2e=annual_total,
        safeguard_pct=safeguard_pct,
        additionality_factor=additionality_factor,
        leakage_factor=leakage_factor,
        reversal_buffer_factor=reversal_buffer_factor,
    )

    total_net = float(annual_net.sum())

    # ---- Ingreso por carbono (serie anual)
    # Asumimos que "crédito emitible" = tCO2e neta del año (simple MVP).
    # Luego puedes separar "captura" vs "créditos emitibles".
    revenue_carbon = annual_net * price_series.reindex(annual_net.index).fillna(method="ffill").fillna(0.0)

    # ---- Finanzas (multi-línea)
    fin = snc.get("finanzas", {}) or {}
    discount_pct = safe_float(fin.get("tasa_descuento_pct_default", 10.0), 10.0)
    discount_rate = float(discount_pct) / 100.0
    lines = fin.get("lineas", []) or []

    df_lines = build_cashflow_lines(years=years, lines=lines, carbon_revenue_series=revenue_carbon)

    # Neto por año
    df_net = (
        df_lines.groupby("year", as_index=False)["value_usd"].sum()
        .rename(columns={"value_usd": "net_cf_usd"})
        .sort_values("year")
    )
    net_cf_series = pd.Series(df_net["net_cf_usd"].values, index=df_net["year"].values)

    # VPN "con carbono" (porque carbon_linked está incluido como línea)
    npv_with_carbon = npv_from_series(net_cf_series, discount_rate, start_year=start_year)

    # VPN "sin carbono" = quitamos las líneas carbon_linked y recalculamos
    df_lines_no_carbon = df_lines[df_lines["line_name"].str.lower().ne("ingreso por carbono")].copy()
    # Nota: arriba quitamos por nombre; mejor es por tipo (futuro).
    # Para robustez, también quitamos las líneas cuya categoría sea REVENUE y fueron carbon_linked.
    # En MVP: pedimos que esa línea se llame exactamente "Ingreso por carbono" como en el ejemplo.
    df_net_no_carbon = (
        df_lines_no_carbon.groupby("year", as_index=False)["value_usd"].sum()
        .rename(columns={"value_usd": "net_cf_usd"})
        .sort_values("year")
    )
    net_cf_series_no_carbon = pd.Series(
        df_net_no_carbon["net_cf_usd"].values, index=df_net_no_carbon["year"].values
    )
    npv_without_carbon = npv_from_series(net_cf_series_no_carbon, discount_rate, start_year=start_year)

    # Costo marginal (USD/tCO2e) usando costo puro (VPN sin ingreso carbono) / carbono total neto
    mac_usd_per_t = np.inf
    if total_net > 0:
        mac_usd_per_t = float(npv_without_carbon) / float(total_net)

    out = {
        "id": pid,
        "name": name,
        "area_ha": area_ha,
        "years": years,
        "discount_rate": discount_rate,
        "carbon_model": str(model),
        "tco2e_ha_total_default": float(tco2e_ha_total),
        "safeguard_pct": float(safeguard_pct),
        "carbon_annual_net": annual_net,
        "carbon_total_net": float(total_net),
        "carbon_revenue_annual": revenue_carbon,
        "cashflow_lines": df_lines,
        "net_cf_annual": net_cf_series,
        "npv_with_carbon": float(npv_with_carbon),
        "npv_without_carbon": float(npv_without_carbon),
        "mac_usd_per_t": float(mac_usd_per_t),
    }

    if show_debug:
        out["debug"] = {
            "additionality_factor": additionality_factor,
            "leakage_factor": leakage_factor,
            "reversal_buffer_factor": reversal_buffer_factor,
        }

    return out

# -----------------------------
# MACC y portafolio
# -----------------------------
def build_macc_dataframe(projects: List[dict]) -> pd.DataFrame:
    """Tabla base para MACC: ordenada por MAC (costo puro)."""
    rows = []
    for p in projects:
        rows.append(
            {
                "id": p["id"],
                "name": p["name"],
                "area_ha": p["area_ha"],
                "carbon_total_net_t": p["carbon_total_net"],
                "mac_usd_per_t": p["mac_usd_per_t"],
                "npv_without_carbon": p["npv_without_carbon"],
                "npv_with_carbon": p["npv_with_carbon"],
            }
        )
    df = pd.DataFrame(rows)

    # Limpieza: si no hay carbono, mandamos al final
    df["mac_sort"] = df["mac_usd_per_t"].replace([np.inf, -np.inf], np.nan)
    df = df.sort_values(["mac_sort", "mac_usd_per_t"], ascending=[True, True], na_position="last").drop(columns=["mac_sort"])
    return df.reset_index(drop=True)

def portfolio_auto(df_macc: pd.DataFrame, target_t: float) -> Tuple[pd.DataFrame, float]:
    """
    Selecciona SNCs en orden de MAC hasta cumplir target_t (toneladas).
    Nota: MVP asume que cada SNC entra completa (por su potencial máximo).
    Luego podrás hacer "fraccionamiento por área" para llenar exactamente.
    """
    selected = []
    cum = 0.0
    for _, r in df_macc.iterrows():
        if cum >= target_t:
            break
        ab = float(r["carbon_total_net_t"])
        if ab <= 0:
            continue
        selected.append(r)
        cum += ab

    df_sel = pd.DataFrame(selected) if selected else df_macc.iloc[0:0].copy()
    return df_sel, float(cum)

def plot_macc(df_macc: pd.DataFrame, target_t: float) -> go.Figure:
    """
    MACC estilo barras de ancho proporcional al potencial de abatimiento.
    Eje X: abatimiento acumulado (tCO2e)
    Eje Y: MAC (USD/tCO2e)
    """
    if df_macc.empty:
        fig = go.Figure()
        fig.update_layout(
            height=420,
            title="Curva de abatimiento (sin datos)",
            xaxis_title="Abatimiento acumulado (tCO₂e)",
            yaxis_title="Costo marginal (USD/tCO₂e)",
        )
        return fig

    widths = df_macc["carbon_total_net_t"].values.astype(float)
    macs = df_macc["mac_usd_per_t"].values.astype(float)
    names = df_macc["name"].values

    cum_left = np.cumsum(np.r_[0.0, widths[:-1]])
    x_mid = cum_left + widths / 2.0
    cum_total = float(widths.sum())

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x_mid,
            y=macs,
            width=widths,
            text=names,
            hovertemplate=(
                "<b>%{text}</b><br>"
                "MAC: %{y:.2f} USD/tCO₂e<br>"
                "Abatimiento: %{width:,.0f} tCO₂e<br>"
                "X(mid): %{x:,.0f} tCO₂e<br>"
                "<extra></extra>"
            ),
        )
    )

    # Línea meta
    fig.add_vline(
        x=float(target_t),
        line_dash="dash",
        annotation_text="Meta",
        annotation_position="top",
    )

    fig.update_layout(
        height=520,
        title="Curva de abatimiento (MACC) — costo puro (VPN sin ingreso por carbono) / tCO₂e",
        xaxis_title="Abatimiento acumulado (tCO₂e)",
        yaxis_title="Costo marginal (USD/tCO₂e)",
        bargap=0,
    )

    # Ajuste de rango X para que respire
    fig.update_xaxes(range=[0, max(cum_total, target_t) * 1.05])
    return fig

# -----------------------------
# Sidebar: carga catálogo y controles
# -----------------------------
st.sidebar.header("⚙️ Controles principales")

catalog_path = st.sidebar.text_input(
    "Ruta del catálogo YAML",
    value="data/snc_catalog.yaml",
    help="Ejemplo: data/snc_catalog.yaml",
)

# Semilla y horizonte
seed_year = st.sidebar.number_input("Año semilla (precio del carbono)", value=2027, step=1)
start_year = st.sidebar.number_input("Año inicio del proyecto", value=2027, step=1)
end_year = st.sidebar.number_input("Año fin del proyecto", value=2040, step=1)

# Meta de carbono (MtCO2e)
target_mt = st.sidebar.number_input("Meta acumulada (MtCO₂e)", value=5.0, step=0.5)
target_t = float(target_mt) * 1_000_000.0

# Escenarios precio carbono
st.sidebar.subheader("💰 Precio del carbono (USD/tCO₂e)")
seed_price = st.sidebar.number_input("Precio semilla (USD/tCO₂e)", value=30.0, step=1.0)
scenario = st.sidebar.selectbox("Escenario", ["Constante", "Bajo", "Medio", "Alto", "Custom"])
custom_price_json = None
if scenario == "Custom":
    st.sidebar.caption("Opcional: pega un JSON {\"2027\": 30, \"2028\": 35, ...}")
    custom_price_json = st.sidebar.text_area("Serie Custom (JSON)", value="")

mode = st.sidebar.radio("Modo de construcción", ["Auto (optimiza)", "Asistido (decides tú)"], index=0)

advanced = st.sidebar.toggle("🔍 Mostrar detalles técnicos", value=False)

# -----------------------------
# Carga catálogo
# -----------------------------
try:
    catalog = load_yaml_catalog(catalog_path)
    sncs = catalog.get("sncs", [])
    if not isinstance(sncs, list) or len(sncs) == 0:
        st.error("El catálogo YAML no tiene la clave 'sncs:' con una lista.")
        st.stop()
except FileNotFoundError:
    st.error(f"No encuentro el archivo: {catalog_path}")
    st.info("Crea el archivo data/snc_catalog.yaml con las 3 SNC de ejemplo (las que armamos).")
    st.stop()
except Exception as e:
    st.error("Error leyendo el YAML. Revisa indentación/estructura.")
    st.exception(e)
    st.stop()

years = years_range(int(start_year), int(end_year))

# Serie de precios
custom_series = None
if scenario == "Custom" and custom_price_json.strip():
    try:
        raw = json.loads(custom_price_json)
        custom_series = {int(k): float(v) for k, v in raw.items()}
    except Exception:
        st.sidebar.warning("JSON inválido. Se usará constante.")
        custom_series = None

price_series = carbon_price_series(
    years=years,
    seed_year=int(seed_year),
    seed_price=float(seed_price),
    scenario=str(scenario),
    custom_series=custom_series,
)

# -----------------------------
# Edición rápida de áreas (MVP práctico)
# -----------------------------
st.sidebar.subheader("📐 Área por SNC (ha)")
area_overrides: Dict[str, float] = {}
for snc in sncs:
    sid = snc.get("id", "")
    sname = snc.get("nombre", sid)
    default_area = safe_float(snc.get("area_ha_default", 1000.0), 1000.0)
    area_overrides[sid] = st.sidebar.number_input(
        f"{sname}",
        value=float(default_area),
        step=100.0,
        help="Área en hectáreas para esta SNC (puedes ajustar por escenario).",
    )

# -----------------------------
# Cálculo de proyectos
# -----------------------------
projects = []
for snc in sncs:
    sid = snc.get("id", "snc")
    p = compute_project(
        snc=snc,
        global_start_year=int(start_year),
        global_end_year=int(end_year),
        area_override=area_overrides.get(sid),
        price_series=price_series,
        show_debug=advanced,
    )
    projects.append(p)

df_macc = build_macc_dataframe(projects)

# -----------------------------
# Layout principal
# -----------------------------

# =============================
# ESCENA 1 — MACC (protagonista)
# =============================
st.markdown(
    "<div style='background-color:#ffffff; padding:10px 0 0 0;'>"
    "<h2>📉 Curva de abatimiento (MACC)</h2>"
    "</div>",
    unsafe_allow_html=True,
)

# Colorear barras según signo del MAC
df_plot = df_macc.copy()
df_plot["color"] = df_plot["mac_usd_per_t"].apply(
    lambda x: "#2ecc71" if x < 0 else ("#f39c12" if x <= 20 else "#e74c3c")
)

fig = go.Figure()
widths = df_plot["carbon_total_net_t"].values.astype(float)
macs = df_plot["mac_usd_per_t"].values.astype(float)
names = df_plot["name"].values
colors = df_plot["color"].values

cum_left = np.cumsum(np.r_[0.0, widths[:-1]])
x_mid = cum_left + widths / 2.0
cum_total = float(widths.sum())

fig.add_trace(
    go.Bar(
        x=x_mid,
        y=macs,
        width=widths,
        text=names,
        marker_color=colors,
        hovertemplate=(
            "<b>%{text}</b><br>"
            "MAC: %{y:.2f} USD/tCO₂e<br>"
            "Abatimiento: %{width:,.0f} tCO₂e<br>"
            "<extra></extra>"
        ),
    )
)

fig.add_vline(
    x=float(target_t),
    line_dash="dash",
    line_width=2,
    line_color="black",
    annotation_text="Meta",
    annotation_position="top",
)

fig.update_layout(
    height=750,
    title="Costo marginal de abatimiento (VPN sin ingreso por carbono)",
    xaxis_title="Abatimiento acumulado (tCO₂e)",
    yaxis_title="Costo marginal (USD/tCO₂e)",
    bargap=0,
)

fig.update_xaxes(range=[0, max(cum_total, target_t) * 1.05])

st.plotly_chart(fig, use_container_width=True)

# =============================
# ESCENA 2 — Meta (contexto)
# =============================
st.markdown(
    "<div style='background-color:#f0f7ff; padding:20px; border-radius:10px; margin-top:20px;'>"
    "<h3>🎯 Meta de abatimiento</h3>"
    "</div>",
    unsafe_allow_html=True,
)

df_sel, achieved = portfolio_auto(df_macc, target_t=target_t)
gap = max(0.0, target_t - achieved)

c1, c2, c3 = st.columns(3)
c1.metric("Meta (tCO₂e)", f"{target_t:,.0f}")
c2.metric("Abatimiento logrado (tCO₂e)", f"{achieved:,.0f}")
c3.metric("Brecha (tCO₂e)", f"{gap:,.0f}")

# =============================
# ESCENA 3 — Portafolio
# =============================
st.markdown(
    "<div style='background-color:#f6f0ff; padding:20px; border-radius:10px; margin-top:20px;'>"
    "<h3>🧩 Portafolio para cumplir la meta</h3>"
    "</div>",
    unsafe_allow_html=True,
)

if not df_sel.empty:
    st.dataframe(
        df_sel[["name", "carbon_total_net_t", "mac_usd_per_t", "npv_without_carbon", "npv_with_carbon"]]
        .rename(
            columns={
                "name": "SNC",
                "carbon_total_net_t": "Abatimiento (tCO₂e)",
                "mac_usd_per_t": "MAC (USD/tCO₂e)",
                "npv_without_carbon": "VPN sin carbono (USD)",
                "npv_with_carbon": "VPN con carbono (USD)",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("Con las SNC actuales no se alcanza la meta. Ajusta áreas o agrega más soluciones.")

# -----------------------------
# Tablas y detalle (para técnicos curiosos)
# -----------------------------
st.divider()
st.subheader("📋 Tabla base de SNC (para transparencia)")

df_show = df_macc.copy()
df_show["carbon_total_net_mt"] = df_show["carbon_total_net_t"] / 1_000_000.0

st.dataframe(
    df_show.rename(
        columns={
            "name": "SNC",
            "area_ha": "Área (ha)",
            "carbon_total_net_t": "Abatimiento (tCO₂e)",
            "carbon_total_net_mt": "Abatimiento (MtCO₂e)",
            "mac_usd_per_t": "MAC (USD/tCO₂e)",
            "npv_without_carbon": "VPN sin carbono (USD)",
            "npv_with_carbon": "VPN con carbono (USD)",
        }
    )[
        ["SNC", "Área (ha)", "Abatimiento (MtCO₂e)", "MAC (USD/tCO₂e)", "VPN sin carbono (USD)", "VPN con carbono (USD)"]
    ],
    use_container_width=True,
    hide_index=True,
)

# Export simple
csv_bytes = df_show.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Descargar tabla MACC (CSV)", data=csv_bytes, file_name="macc_table.csv", mime="text/csv")

# -----------------------------
# Detalle por SNC (capas de curiosidad)
# -----------------------------
with st.expander("🧪 Detalle por SNC (carbono anual, flujos, supuestos)"):
    chosen = st.selectbox("Selecciona una SNC para ver detalle", options=[p["name"] for p in projects])
    p = next(x for x in projects if x["name"] == chosen)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Área (ha)", f"{p['area_ha']:,.0f}")
        st.metric("Carbono total neto (tCO₂e)", f"{p['carbon_total_net']:,.0f}")
        st.metric("Modelo carbono", p["carbon_model"])
    with c2:
        st.metric("MAC (USD/tCO₂e)", f"{p['mac_usd_per_t']:.2f}" if np.isfinite(p["mac_usd_per_t"]) else "∞")
        st.metric("VPN sin carbono (USD)", f"{p['npv_without_carbon']:,.0f}")
        st.metric("VPN con carbono (USD)", f"{p['npv_with_carbon']:,.0f}")
    with c3:
        st.metric("Tasa descuento", f"{p['discount_rate']*100:.1f}%")
        st.metric("Salvaguardas", f"{p['safeguard_pct']:.1f}%")
        if advanced and "debug" in p:
            st.caption(f"Debug ajustes: {p['debug']}")

    # Carbono anual + ingreso carbono anual
    df_detail = pd.DataFrame(
        {
            "Año": p["carbon_annual_net"].index.astype(int),
            "ΔCO₂e neto (tCO₂e)": p["carbon_annual_net"].values.astype(float),
            "Precio carbono (USD/t)": price_series.reindex(p["carbon_annual_net"].index).values.astype(float),
            "Ingreso carbono (USD)": p["carbon_revenue_annual"].values.astype(float),
        }
    )
    st.write("**Carbono anual neto e ingresos por carbono:**")
    st.dataframe(df_detail, use_container_width=True, hide_index=True)

    # Flujos: tabla pivot (año x línea)
    df_lines = p["cashflow_lines"].copy()
    if not df_lines.empty:
        pivot = df_lines.pivot_table(
            index="year",
            columns="line_name",
            values="value_usd",
            aggfunc="sum",
            fill_value=0.0,
        ).sort_index()
        pivot["NETO"] = pivot.sum(axis=1)
        st.write("**Flujo de caja por año (USD) — por línea:**")
        st.dataframe(pivot, use_container_width=True)

        # Plot neto
        fig_cf = go.Figure()
        fig_cf.add_trace(go.Scatter(x=pivot.index, y=pivot["NETO"], mode="lines+markers", name="NETO"))
        fig_cf.update_layout(
            height=360,
            title="Flujo neto anual (USD)",
            xaxis_title="Año",
            yaxis_title="USD",
        )
        st.plotly_chart(fig_cf, use_container_width=True)
    else:
        st.info("No hay líneas financieras en esta SNC. Agrega 'finanzas.lineas' en el YAML.")

st.success("Prototipo listo. Siguiente paso natural: ampliar de 3 a 20 SNC (mismo formato), luego incertidumbre y mapa (Fase A).")
