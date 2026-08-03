"""
=============================================================================
  RMath Portfolio Risk Analyzer — Real Streamlit Web Application
  Backed by Rust-powered Vector, Array, linalg, stats, and constants
=============================================================================
"""
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import time
import math
import random
from datetime import datetime, timedelta

# ── RMath imports (Rust-backed, zero-GIL) ──────────────────────────────────
from rmath import Vector, Array
from rmath import stats as rm_stats

# ══════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="RMath Portfolio Risk Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: 700; color: #0F172A; }
    .metric-card { background: #ffffff; border: 1px solid #d1d5db; border-radius: 12px; padding: 16px; text-align: left; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06); }
    .metric-value { font-size: 1.75rem; font-weight: 700; color: #0F172A; }
    .metric-label { font-size: 0.9rem; color: #334155; line-height: 1.4; }
    .positive { color: #0F766E; }
    .negative { color: #B91C1C; }
    .info-box { background: #f8fafc; border-left: 4px solid #0f172a; padding: 14px; border-radius: 8px; color: #0f172a; }
    .badge { background: #0F172A; color: white; padding: 4px 10px; border-radius: 6px; font-size: 0.75rem; }
</style>
""", unsafe_allow_html=True)

SQRT_252 = math.sqrt(252.0)

# ══════════════════════════════════════════════════════════════════════════
#  DATA GENERATION — uses @st.cache_resource (no pickling)
#  Returns: plain Python lists (pickle-safe) + precomputed stats
# ══════════════════════════════════════════════════════════════════════════

@st.cache_resource(ttl=300)
def generate_market_data(n_assets=5, n_days=1260, seed=42):
    """Generate synthetic daily returns. Stored as plain lists for caching."""
    random.seed(seed)
    rng = np.random.default_rng(seed)

    ASSETS = {
        "S&P 500 ETF":   {"mu": 0.0008, "sigma": 0.012},
        "Nasdaq 100":    {"mu": 0.0010, "sigma": 0.016},
        "Treasury Bond": {"mu": 0.0002, "sigma": 0.004},
        "Gold":          {"mu": 0.0004, "sigma": 0.008},
        "Emerging Mkt":  {"mu": 0.0006, "sigma": 0.018},
        "Real Estate":   {"mu": 0.0005, "sigma": 0.010},
        "Small Cap":     {"mu": 0.0009, "sigma": 0.020},
        "Corp Bond":     {"mu": 0.0003, "sigma": 0.005},
        "Commodity":     {"mu": 0.0001, "sigma": 0.014},
        "Tech Sector":   {"mu": 0.0012, "sigma": 0.022},
    }

    selected = list(ASSETS.keys())[:n_assets]
    names = selected
    t0 = time.perf_counter()

    n_factors = 3
    factor_loadings = np.random.uniform(0.3, 0.9, (n_assets, n_factors))
    specific_risk = np.random.uniform(0.002, 0.008, n_assets)
    factor_rets = rng.normal(0, 1, (n_days, n_factors)) * np.array([0.008, 0.005, 0.003])

    returns_data = {}
    for idx, name in enumerate(selected):
        info = ASSETS[name]
        common = factor_rets @ factor_loadings[idx]
        specific = rng.normal(0, specific_risk[idx], n_days)
        daily = info["mu"] + common + specific
        daily = np.clip(daily, -0.15, 0.15).tolist()  # plain list — pickle-safe

        # Compute stats via RMath Vector temp object
        v = Vector(daily)
        returns_data[name] = {
            "list": daily,
            "mean": float(v.mean()),
            "std": float(v.std_dev()),
            "sharpe": (float(v.mean()) * 252) / (float(v.std_dev()) * SQRT_252)
                      if float(v.std_dev()) > 1e-12 else 0.0,
        }

    t1 = time.perf_counter()

    # Price DataFrame
    dates = [datetime(2020, 1, 2) + timedelta(days=i) for i in range(n_days)]
    prices_df = pd.DataFrame(index=dates)
    for name in selected:
        cum_ret = 100.0
        prices = []
        for r in returns_data[name]["list"]:
            cum_ret *= 1.0 + r
            prices.append(cum_ret)
        prices_df[name] = prices

    returns_df = pd.DataFrame(index=dates)
    for name in selected:
        returns_df[name] = returns_data[name]["list"]

    return returns_data, prices_df, returns_df, names, t1 - t0

# ══════════════════════════════════════════════════════════════════════════
#  COMPUTATIONS — NOT cached (creates RMath objects locally)
# ══════════════════════════════════════════════════════════════════════════

def compute_efficient_frontier(returns_data, names, n_portfolios=5000):
    """Efficient frontier via RMath Array/Vector (not cached)."""
    n = len(names)

    # Build return matrix from plain lists
    cols = [returns_data[name]["list"] for name in names]
    arr_data = [[cols[j][i] for j in range(n)] for i in range(len(cols[0]))]
    rm_arr = Array(arr_data)

    t0 = time.perf_counter()
    mean_vec = Vector([returns_data[name]["mean"] for name in names])
    cov_mat = rm_arr.covariance()
    t1 = time.perf_counter()

    rng = np.random.default_rng(42)
    weights_list = []
    for _ in range(n_portfolios):
        w = rng.random(n)
        w = (w / w.sum()).tolist()
        weights_list.append(w)

    rets = np.zeros(n_portfolios)
    stds = np.zeros(n_portfolios)
    sharpes = np.zeros(n_portfolios)

    for i, w in enumerate(weights_list):
        w_vec = Vector(w)
        port_ret = w_vec.dot(mean_vec)

        w_arr = Array([[x] for x in w])
        sw = cov_mat.matmul(w_arr)
        pvar = float(sw.t().matmul(w_arr).sum_all())
        pstd = math.sqrt(pvar) if pvar > 0 else 0.0

        rets[i] = port_ret * 252
        stds[i] = pstd * SQRT_252
        sharpes[i] = rets[i] / stds[i] if stds[i] > 1e-12 else 0.0

    t2 = time.perf_counter()
    ms_idx = int(np.argmax(sharpes))
    mv_idx = int(np.argmin(stds))

    return {
        "returns": rets, "stds": stds, "sharpes": sharpes,
        "max_sharpe": {"w": weights_list[ms_idx], "r": float(rets[ms_idx]),
                       "s": float(stds[ms_idx]), "ratio": float(sharpes[ms_idx])},
        "min_vol": {"w": weights_list[mv_idx], "r": float(rets[mv_idx]),
                    "s": float(stds[mv_idx])},
        "mean_vec": mean_vec, "cov_mat": cov_mat,
        "cov_time": t1 - t0, "total_time": t2 - t0,
    }


def compute_var_cvar(returns_data, names, weights, alpha=0.05):
    """VaR & CVaR using RMath Vector."""
    port = None
    for i, name in enumerate(names):
        scaled = Vector(returns_data[name]["list"]).mul_scalar(weights[i])
        if port is None:
            port = scaled
        else:
            port = port.add(scaled)

    sorted_ret = port.sort()
    n = len(sorted_ret)
    idx = max(0, int(n * alpha) - 1)
    var = float(sorted_ret[idx])
    tail = [float(sorted_ret[j]) for j in range(idx + 1)]
    cvar = sum(tail) / len(tail) if tail else var

    return {"daily_var": var, "daily_cvar": cvar,
            "ann_var": var * SQRT_252, "ann_cvar": cvar * SQRT_252,
            "port_list": [float(x) for x in port]}


def compute_corr_matrix(returns_data, names):
    """Correlation matrix via RMath stats.correlation()."""
    n = len(names)
    m = np.zeros((n, n))
    for i in range(n):
        vi = Vector(returns_data[names[i]]["list"])
        for j in range(n):
            vj = Vector(returns_data[names[j]]["list"])
            m[i, j] = rm_stats.correlation(vi, vj)
    return m


# ══════════════════════════════════════════════════════════════════════════
#  UI
# ══════════════════════════════════════════════════════════════════════════

def main():
    st.sidebar.markdown('<div class="main-header">Portfolio Analyzer</div>', unsafe_allow_html=True)
    st.sidebar.markdown('<span class="badge">Powered by RMath (Rust)</span>', unsafe_allow_html=True)
    st.sidebar.markdown("---")

    n_assets = st.sidebar.slider("Number of Assets", 3, 10, 5)
    n_days = st.sidebar.slider("Historical Days", 252, 2520, 1260, step=126)

    if st.sidebar.button("🔄 Generate New Data", type="primary", use_container_width=True):
        st.cache_resource.clear()

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Risk Parameters")
    confidence = st.sidebar.select_slider("VaR Confidence", options=[0.01, 0.025, 0.05, 0.10], value=0.05)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Asset Weights")
    use_custom = st.sidebar.checkbox("Use custom weights", value=False)

    with st.spinner("Generating market data with RMath (Rust-backed)..."):
        rd, pdf, rdf, names, gen_time = generate_market_data(n_assets, n_days)

    st.sidebar.success(f"✅ {n_days} days × {n_assets} assets in {gen_time*1000:.1f}ms")

    custom_weights = None
    if use_custom:
        st.sidebar.markdown("### Custom Weights")
        custom_weights = []
        remaining = 1.0
        for i, name in enumerate(names):
            if i < len(names) - 1:
                w = st.sidebar.slider(f"{name[:12]}", 0.0, remaining,
                                      max(0.01, remaining / (n_assets - i)), 0.01)
                custom_weights.append(w)
                remaining -= w
            else:
                custom_weights.append(max(0.0, round(remaining, 4)))

    weights = custom_weights if use_custom else [1.0 / n_assets] * n_assets

    # ── Compute portfolio stats ──────────────────────────────────────────
    with st.spinner("Computing risk metrics with RMath..."):
        t0 = time.perf_counter()
        frontier = compute_efficient_frontier(rd, names, 2000)
        risk = compute_var_cvar(rd, names, weights, confidence)
        t1 = time.perf_counter()

    w_vec = Vector(weights)
    port_ret = w_vec.dot(frontier["mean_vec"]) * 252
    w_arr = Array([[x] for x in weights])
    sw = frontier["cov_mat"].matmul(w_arr)
    pvar = float(sw.t().matmul(w_arr).sum_all())
    port_std = math.sqrt(pvar) * SQRT_252 if pvar > 0 else 0
    port_sharpe = port_ret / port_std if port_std > 1e-12 else 0

    # ── Header ───────────────────────────────────────────────────────────
    st.markdown('<div class="main-header">Portfolio Risk Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="info-box">⚡ Powered by <b>RMath</b> (Rust-backed Vector/Array). '
        f'{n_days:,} days × {n_assets} assets. '
        f'Frontier computed in {(t1-t0)*1000:.1f} ms.</div>',
        unsafe_allow_html=True
    )

    tab1, tab2, tab3, tab4 = st.tabs(["Price Chart", "Risk Metrics", "Efficient Frontier", "Asset Analysis"])

    # ════════════════ TAB 1: Price Chart ════════════════
    with tab1:
        col1, col2 = st.columns([3, 1])
        with col1:
            fig = go.Figure()
            for name in names:
                fig.add_trace(go.Scatter(x=pdf.index, y=pdf[name], name=name, mode='lines', line=dict(width=1.5)))
            fig.update_layout(title="Asset Price History (Normalized to 100)", xaxis_title="Date", yaxis_title="Price",
                              height=500, hovermode='x unified', template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("### Asset Stats")
            for name in names:
                r = rd[name]
                st.markdown(f"""
                <div class="metric-card" style="margin-bottom: 8px;">
                    <div style="font-weight: 600; font-size: 0.85rem;">{name}</div>
                    <div class="metric-value" style="font-size: 1.1rem;">{r['mean']*252*100:+.2f}%</div>
                    <div class="metric-label">Vol: {r['std']*SQRT_252*100:.2f}% | Sharpe: {r['sharpe']:.2f}</div>""", unsafe_allow_html=True)

    # ════════════════ TAB 2: Risk Metrics ════════════════
    with tab2:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Annual Return</div>'
                        f'<div class="metric-value {"positive" if port_ret>0 else "negative"}">{port_ret*100:+.2f}%</div>',
                        unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Annual Volatility</div>'
                        f'<div class="metric-value">{port_std*100:.2f}%</div>', unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Sharpe Ratio</div>'
                        f'<div class="metric-value">{port_sharpe:.3f}</div>', unsafe_allow_html=True)
        with col4:
            st.markdown(f'<div class="metric-card"><div class="metric-label">VaR (α={confidence})</div>'
                        f'<div class="metric-value negative">{risk["ann_var"]*100:.2f}%</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            port_list = risk["port_list"]
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=[r*100 for r in port_list], nbinsx=80, marker_color='#1E3A5F', opacity=0.7))
            fig.add_vline(x=risk["daily_var"]*100, line_color="red", line_width=2,
                          annotation_text=f"VaR ({confidence*100}%): {risk['daily_var']*100:.2f}%", annotation_position="top")
            fig.add_vline(x=risk["daily_cvar"]*100, line_color="darkred", line_width=2, line_dash="dash",
                          annotation_text=f"CVaR: {risk['daily_cvar']*100:.2f}%", annotation_position="bottom")
            fig.update_layout(title=f"Return Distribution (VaR & CVaR at α={confidence})",
                              xaxis_title="Daily Return (%)", yaxis_title="Frequency", height=400, template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            cum_ret, peak = 1.0, 1.0
            dd_list = []
            for r in port_list:
                cum_ret *= 1.0 + r
                peak = max(peak, cum_ret)
                dd_list.append((cum_ret - peak) / peak * 100)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=pdf.index, y=dd_list, fill='tozeroy', name='Drawdown',
                                     line=dict(color='#D32F2F', width=1), fillcolor='rgba(211,47,47,0.1)'))
            fig.update_layout(title="Portfolio Drawdown", xaxis_title="Date", yaxis_title="Drawdown (%)",
                              height=400, template='plotly_white', yaxis=dict(ticksuffix='%'))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Correlation Matrix (RMath stats.correlation)")
        corr_m = compute_corr_matrix(rd, names)
        fig = go.Figure(data=go.Heatmap(z=corr_m, x=names, y=names, colorscale='RdBu_r', zmin=-1, zmax=1,
                                        text=[[f"{corr_m[i,j]:.3f}" for j in range(len(names))] for i in range(len(names))],
                                        texttemplate='%{text}', textfont=dict(size=10)))
        fig.update_layout(title="Asset Correlation Heatmap", height=400, template='plotly_white', xaxis=dict(tickangle=45))
        st.plotly_chart(fig, use_container_width=True)

    # ════════════════ TAB 3: Efficient Frontier ════════════════
    with tab3:
        st.markdown(f'<div class="info-box">⚡ {len(frontier["returns"])} portfolios | '
                    f'Total: {frontier["total_time"]*1000:.1f} ms (cov: {frontier["cov_time"]*1000:.1f} ms).</div>',
                    unsafe_allow_html=True)

        col1, col2 = st.columns([3, 1])
        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=frontier["stds"]*100, y=frontier["returns"]*100, mode='markers',
                                     marker=dict(color=frontier["sharpes"], colorscale='Viridis', size=4,
                                                 colorbar=dict(title="Sharpe"), showscale=True),
                                     name='Portfolios',
                                     hovertemplate='Risk: %{x:.2f}%<br>Return: %{y:.2f}%<br>Sharpe: %{marker.color:.3f}<extra></extra>'))
            ms = frontier["max_sharpe"]
            fig.add_trace(go.Scatter(x=[ms["s"]*100], y=[ms["r"]*100], mode='markers+text',
                                     marker=dict(symbol='star', size=20, color='gold', line=dict(width=2, color='black')),
                                     name=f'Max Sharpe ({ms["ratio"]:.3f})', text=['Max Sharpe'], textposition='top center'))
            mv = frontier["min_vol"]
            fig.add_trace(go.Scatter(x=[mv["s"]*100], y=[mv["r"]*100], mode='markers+text',
                                     marker=dict(symbol='diamond', size=16, color='lime', line=dict(width=2, color='black')),
                                     name=f'Min Vol ({mv["s"]*100:.2f}%)', text=['Min Vol'], textposition='bottom center'))
            fig.add_trace(go.Scatter(x=[port_std*100], y=[port_ret*100], mode='markers+text',
                                     marker=dict(symbol='circle', size=14, color='red', line=dict(width=2, color='black')),
                                     name='Current', text=['Current'], textposition='top right'))
            fig.update_layout(xaxis_title="Annual Risk (%)", yaxis_title="Annual Return (%)",
                              height=550, template='plotly_white', hovermode='closest',
                              legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### 🥇 Max Sharpe")
            st.markdown(f"- Return: {ms['r']*100:.2f}%\n- Risk: {ms['s']*100:.2f}%\n- Sharpe: {ms['ratio']:.3f}")
            st.markdown("#### 🛡️ Min Volatility")
            st.markdown(f"- Return: {mv['r']*100:.2f}%\n- Risk: {mv['s']*100:.2f}%")
            st.markdown("#### 📊 Weights")
            for i, name in enumerate(names):
                st.markdown(f"- {name}: {weights[i]*100:.1f}%")

    # ════════════════ TAB 4: Asset Analysis ════════════════
    with tab4:
        col1, col2 = st.columns([2, 1])
        with col1:
            window = st.select_slider("Rolling Window (days)", options=[21, 63, 126, 252], value=63)
            fig = go.Figure()
            for name in names:
                rets = rd[name]["list"]
                vols = []
                for i in range(window, len(rets)):
                    v = Vector(rets[i-window:i])
                    vols.append(float(v.std_dev()) * SQRT_252 * 100)
                fig.add_trace(go.Scatter(x=pdf.index[window:], y=vols, name=name, mode='lines', line=dict(width=1)))
            fig.update_layout(title=f"Rolling {window}-Day Annualized Volatility",
                              xaxis_title="Date", yaxis_title="Volatility (%)", height=400, template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("### Risk-Adjusted Returns")
            for name in names:
                r = rd[name]
                a_ret = r["mean"]*252*100
                a_vol = r["std"]*SQRT_252*100
                r_list = r["list"]
                sk = rm_stats.skewness(r_list)
                ku = rm_stats.kurtosis(r_list)
                c = 'green' if a_ret > 0 else 'red'
                st.markdown(f"""
                <div class="metric-card" style="margin-bottom:8px;text-align:left;padding:10px;">
                    <div style="font-weight:600;">{name}</div>
                    <table style="width:100%;font-size:0.85rem;">
                        <tr><td>Return</td><td><b style="color:{c};">{a_ret:+.2f}%</b></td></tr>
                        <tr><td>Volatility</td><td><b>{a_vol:.2f}%</b></td></tr>
                        <tr><td>Skewness</td><td><b>{sk:.3f}</b></td></tr>
                        <tr><td>Kurtosis</td><td><b>{ku:.3f}</b></td></tr>
                    </table>
                </div>
                """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
