# dashboard/app.py
"""
Streamlit dashboard for the ST-GNN Statistical Arbitrage Engine.
5 tabs: Performance, Rankings, Graph, Explainability, Experiments.
"""
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title="ST-GNN StatArb", layout="wide", page_icon="📊")

# --- Custom CSS ---
st.markdown("""
<style>
    .stMetric {background: linear-gradient(135deg, #1a1a2e, #16213e); 
               border-radius: 10px; padding: 15px; border: 1px solid #0f3460;}
    .stTabs [data-baseweb="tab-list"] {gap: 8px;}
    .stTabs [data-baseweb="tab"] {background-color: #1a1a2e; border-radius: 4px 4px 0 0;}
</style>
""", unsafe_allow_html=True)

st.title("🧠 ST-GNN Statistical Arbitrage Engine")

@st.cache_data
def load_strategy_data():
    ret_path = Path("data/processed/strategy_returns.csv")
    if not ret_path.exists():
        return None
    strat = pd.read_csv(ret_path, index_col=0, parse_dates=True)
    strat.columns = ['Strategy']
    return strat

@st.cache_data
def load_benchmark(ticker, start, end):
    try:
        data = yf.download(ticker, start=start, end=end, progress=False)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        return data['Close'].pct_change().dropna()
    except Exception:
        return None

returns_df = load_strategy_data()

if returns_df is None:
    st.error("⚠️ No backtest data found. Run `python -m scripts.backtest` first.")
    st.stop()

# Load benchmarks
start, end = returns_df.index.min(), returns_df.index.max()
spy_ret = load_benchmark("SPY", start, end)
qqq_ret = load_benchmark("QQQ", start, end)

# Align all series
aligned = returns_df.copy()
if spy_ret is not None:
    spy_ret.index = spy_ret.index.tz_localize(None)
    aligned['SPY'] = spy_ret
if qqq_ret is not None:
    qqq_ret.index = qqq_ret.index.tz_localize(None)
    aligned['QQQ'] = qqq_ret
aligned = aligned.fillna(0)
cum = (1 + aligned).cumprod() - 1

# === TABS ===
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Performance", "📋 Rankings", "🕸️ Graph", "🔍 Explainability", "🧪 Experiments"
])

# ---- TAB 1: Performance ----
with tab1:
    # Top metrics
    ann_ret = aligned['Strategy'].mean() * 252
    ann_vol = aligned['Strategy'].std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum_ret = cum['Strategy'].iloc[-1]
    dd = ((1 + aligned['Strategy']).cumprod().cummax() - (1 + aligned['Strategy']).cumprod())
    max_dd = (dd / (1 + aligned['Strategy']).cumprod().cummax()).max()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Return", f"{cum_ret*100:.1f}%")
    c2.metric("Ann. Return", f"{ann_ret*100:.1f}%")
    c3.metric("Ann. Volatility", f"{ann_vol*100:.1f}%")
    c4.metric("Sharpe Ratio", f"{sharpe:.2f}")
    c5.metric("Max Drawdown", f"{-max_dd*100:.1f}%")

    # Equity curve
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cum.index, y=cum['Strategy']*100,
                             name='ST-GNN Strategy', line=dict(color='#00ff88', width=2.5)))
    if 'SPY' in cum.columns:
        fig.add_trace(go.Scatter(x=cum.index, y=cum['SPY']*100,
                                 name='SPY', line=dict(color='#ff6b6b', width=1, dash='dot')))
    if 'QQQ' in cum.columns:
        fig.add_trace(go.Scatter(x=cum.index, y=cum['QQQ']*100,
                                 name='QQQ', line=dict(color='#4ecdc4', width=1, dash='dot')))
    fig.update_layout(template="plotly_dark", title="Cumulative Returns (%)",
                      xaxis_title="Date", yaxis_title="Return %", height=450, hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    # Monthly returns heatmap
    st.subheader("Monthly Returns Heatmap")
    monthly = aligned['Strategy'].resample('ME').apply(lambda x: (1+x).prod()-1)
    monthly_df = pd.DataFrame({'Return': monthly.values * 100},
                              index=monthly.index)
    monthly_df['Year'] = monthly_df.index.year
    monthly_df['Month'] = monthly_df.index.month_name().str[:3]
    pivot = monthly_df.pivot_table(values='Return', index='Year', columns='Month')
    month_order = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    pivot = pivot.reindex(columns=[m for m in month_order if m in pivot.columns])
    fig2 = px.imshow(pivot, color_continuous_scale='RdYlGn', aspect='auto',
                     labels={'color': 'Return %'}, title="Monthly Returns (%)")
    fig2.update_layout(template="plotly_dark", height=300)
    st.plotly_chart(fig2, use_container_width=True)

    # Rolling Sharpe
    st.subheader("Rolling 60-Day Sharpe Ratio")
    rolling_sharpe = (aligned['Strategy'].rolling(60).mean() * 252) / \
                     (aligned['Strategy'].rolling(60).std() * np.sqrt(252))
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=rolling_sharpe.index, y=rolling_sharpe,
                              fill='tozeroy', line=dict(color='#a855f7')))
    fig3.add_hline(y=0, line_dash="dash", line_color="gray")
    fig3.update_layout(template="plotly_dark", height=300, yaxis_title="Sharpe Ratio")
    st.plotly_chart(fig3, use_container_width=True)

# ---- TAB 2: Rankings ----
with tab2:
    st.subheader("📋 Daily Stock Rankings")
    
    rankings_path = Path("data/processed/daily_rankings.parquet")
    
    if not rankings_path.exists():
        st.warning("⚠️ No rankings data found. Run `python -m scripts.backtest` to generate predictions.")
        st.markdown("""
        **How to interpret rankings:**
        - **Rank 1-20** (Top Quintile) → **LONG** positions
        - **Rank 81-100** (Bottom Quintile) → **SHORT** positions  
        - **Rank 21-80** → No position (neutral)
        """)
    else:
        @st.cache_data
        def load_rankings():
            return pd.read_parquet(rankings_path)
        
        rankings = load_rankings()
        available_dates = rankings.index.tolist()
        
        # Date selector
        col_date, col_info = st.columns([2, 3])
        with col_date:
            selected_date = st.selectbox(
                "Select Trading Day",
                options=available_dates,
                index=len(available_dates) - 1,  # Default: most recent
                format_func=lambda d: d.strftime("%Y-%m-%d (%A)")
            )
        with col_info:
            st.markdown(f"**{len(available_dates)}** trading days available "
                        f"({available_dates[0].strftime('%Y-%m-%d')} → "
                        f"{available_dates[-1].strftime('%Y-%m-%d')})")
        
        # Get scores for the selected day
        day_scores = rankings.loc[selected_date].dropna()
        
        # Build the rankings table
        rank_df = pd.DataFrame({
            'Ticker': day_scores.index,
            'Score': day_scores.values,
        })
        rank_df['Rank'] = rank_df['Score'].rank(ascending=False, method='first').astype(int)
        rank_df = rank_df.sort_values('Rank')
        
        num_stocks = len(rank_df)
        q_size = max(1, num_stocks // 5)
        
        def assign_position(rank):
            if rank <= q_size:
                return "🟢 LONG"
            elif rank > num_stocks - q_size:
                return "🔴 SHORT"
            else:
                return "⚪ Neutral"
        
        rank_df['Position'] = rank_df['Rank'].apply(assign_position)
        rank_df['Score'] = rank_df['Score'].round(4)
        
        # Summary metrics
        longs = rank_df[rank_df['Position'] == '🟢 LONG']
        shorts = rank_df[rank_df['Position'] == '🔴 SHORT']
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Stocks", num_stocks)
        m2.metric("Long Positions", len(longs))
        m3.metric("Short Positions", len(shorts))
        m4.metric("Spread (Top - Bottom)", f"{longs['Score'].mean() - shorts['Score'].mean():.4f}")
        
        # Show top & bottom side by side
        st.markdown("---")
        col_long, col_short = st.columns(2)
        
        with col_long:
            st.markdown("#### 🟢 Top 20 — LONG")
            long_display = longs[['Rank', 'Ticker', 'Score']].reset_index(drop=True)
            long_display.index = long_display.index + 1
            st.dataframe(long_display, use_container_width=True, height=500)
        
        with col_short:
            st.markdown("#### 🔴 Bottom 20 — SHORT")
            short_display = shorts[['Rank', 'Ticker', 'Score']].reset_index(drop=True)
            short_display.index = short_display.index + 1
            st.dataframe(short_display, use_container_width=True, height=500)
        
        # Score distribution
        st.markdown("---")
        st.subheader("Cross-Sectional Score Distribution")
        
        colors = ['#00ff88' if p == '🟢 LONG' else '#ff4444' if p == '🔴 SHORT' else '#888888' 
                  for p in rank_df['Position']]
        
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=rank_df['Ticker'],
            y=rank_df['Score'],
            marker_color=colors,
            hovertemplate='<b>%{x}</b><br>Score: %{y:.4f}<br>Rank: %{customdata}<extra></extra>',
            customdata=rank_df['Rank']
        ))
        fig_bar.update_layout(
            template="plotly_dark",
            title=f"Model Scores — {selected_date.strftime('%Y-%m-%d')}",
            xaxis_title="Ticker (Ranked Best → Worst)",
            yaxis_title="Predicted Score",
            height=400,
            xaxis=dict(tickangle=45, tickfont=dict(size=8)),
        )
        fig_bar.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
        st.plotly_chart(fig_bar, use_container_width=True)
        
        # Full table (expandable)
        with st.expander("📊 Full Rankings Table (All 100 Stocks)", expanded=False):
            st.dataframe(
                rank_df[['Rank', 'Ticker', 'Score', 'Position']].reset_index(drop=True),
                use_container_width=True,
                height=600
            )

# ---- TAB 3: Graph Visualization ----
with tab3:
    st.subheader("🕸️ Multi-Relational Graph Structure")
    
    graphs_dir = Path("data/processed/graphs")
    graph_files = sorted(graphs_dir.glob("graph_*.pt")) if graphs_dir.exists() else []
    
    if not graph_files:
        st.warning("⚠️ No graph snapshots found. Run `python -m scripts.build_graphs` first.")
    else:
        import torch
        
        # GICS sector colors for nodes
        SECTOR_COLORS = {
            "Technology": "#00d4ff", "Communication Services": "#ff6b6b",
            "Consumer Discretionary": "#ffd93d", "Health Care": "#6bcb77",
            "Consumer Staples": "#ff8c42", "Industrials": "#a855f7",
            "Financials": "#38bdf8", "Utilities": "#f472b6",
            "Energy": "#fb923c", "Unknown": "#888888"
        }
        
        # Load universe ticker list + sector map
        try:
            from src.data.universe import UniverseManager
            from src.utils.helpers import GICS_SECTOR_MAP
            universe = UniverseManager()
            tickers = universe.tickers
        except Exception:
            tickers = [f"N{i}" for i in range(100)]
            GICS_SECTOR_MAP = {}
        
        # Build date list from filenames
        graph_dates = []
        for f in graph_files:
            try:
                d = pd.Timestamp(f.stem.replace("graph_", ""))
                graph_dates.append((d, f))
            except Exception:
                continue
        
        # Date selector
        col_gd, col_gs = st.columns([2, 3])
        with col_gd:
            selected_graph_idx = st.slider(
                "Select Trading Day",
                min_value=0, max_value=len(graph_dates) - 1,
                value=len(graph_dates) - 1,
                format="%d"
            )
        selected_gdate, selected_gfile = graph_dates[selected_graph_idx]
        with col_gs:
            st.markdown(f"**Date:** {selected_gdate.strftime('%Y-%m-%d (%A)')} &nbsp;|&nbsp; "
                        f"**{len(graph_dates)}** snapshots available")
        
        # Load graph
        @st.cache_data
        def load_graph(path_str):
            g = torch.load(path_str, weights_only=False)
            return {
                'edge_index': g['edge_index'].numpy(),
                'edge_type': g['edge_type'].numpy(),
            }
        
        gdata = load_graph(str(selected_gfile))
        edge_index = gdata['edge_index']
        edge_type = gdata['edge_type']
        
        # Edge statistics
        n_sector = int((edge_type == 0).sum())
        n_supply = int((edge_type == 1).sum())
        n_corr = int((edge_type == 2).sum())
        n_total = len(edge_type)
        
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Total Edges", f"{n_total:,}")
        e2.metric("🟢 Sector", f"{n_sector:,}")
        e3.metric("🔵 Supply Chain", f"{n_supply:,}")
        e4.metric("🔴 Correlation", f"{n_corr:,}")
        
        # Edge type filter
        st.markdown("---")
        show_types = st.multiselect(
            "Show Edge Types",
            options=["🟢 Sector", "🔵 Supply Chain", "🔴 Correlation"],
            default=["🟢 Sector", "🔵 Supply Chain", "🔴 Correlation"]
        )
        type_map = {"🟢 Sector": 0, "🔵 Supply Chain": 1, "🔴 Correlation": 2}
        active_types = set(type_map[t] for t in show_types)
        
        # Compute node layout (circular, grouped by sector)
        @st.cache_data
        def compute_layout(ticker_list):
            # Group by sector, arrange in sector arcs
            sector_groups = {}
            for i, t in enumerate(ticker_list):
                sec = GICS_SECTOR_MAP.get(t, "Unknown")
                if sec not in sector_groups:
                    sector_groups[sec] = []
                sector_groups[sec].append(i)
            
            positions = {}
            angle = 0
            for sector, indices in sorted(sector_groups.items()):
                arc_per_node = (2 * np.pi / len(ticker_list))
                for j, idx in enumerate(indices):
                    x = np.cos(angle) * (1.0 + 0.15 * (j % 3))
                    y = np.sin(angle) * (1.0 + 0.15 * (j % 3))
                    positions[idx] = (x, y)
                    angle += arc_per_node
            return positions
        
        pos = compute_layout(tickers)
        
        # Build edge traces per type
        edge_colors = {0: "rgba(0, 212, 255, 0.15)", 1: "rgba(56, 189, 248, 0.3)", 2: "rgba(255, 107, 107, 0.2)"}
        edge_names = {0: "Sector", 1: "Supply Chain", 2: "Correlation"}
        
        fig_graph = go.Figure()
        
        for etype in [0, 1, 2]:
            if etype not in active_types:
                continue
            mask = edge_type == etype
            ex, ey = [], []
            for k in range(len(edge_type)):
                if not mask[k]:
                    continue
                u, v = edge_index[0, k], edge_index[1, k]
                if u in pos and v in pos:
                    ex += [pos[u][0], pos[v][0], None]
                    ey += [pos[u][1], pos[v][1], None]
            
            fig_graph.add_trace(go.Scatter(
                x=ex, y=ey, mode='lines',
                line=dict(color=edge_colors[etype], width=0.5 if etype == 0 else 1.0),
                name=edge_names[etype], hoverinfo='skip'
            ))
        
        # Node trace
        node_x = [pos[i][0] for i in range(len(tickers)) if i in pos]
        node_y = [pos[i][1] for i in range(len(tickers)) if i in pos]
        node_colors = [SECTOR_COLORS.get(GICS_SECTOR_MAP.get(tickers[i], "Unknown"), "#888") 
                       for i in range(len(tickers)) if i in pos]
        node_text = [f"{tickers[i]}<br>{GICS_SECTOR_MAP.get(tickers[i], 'Unknown')}" 
                     for i in range(len(tickers)) if i in pos]
        node_labels = [tickers[i] for i in range(len(tickers)) if i in pos]
        
        # Compute node degree for sizing
        degree = np.zeros(len(tickers))
        for k in range(len(edge_type)):
            if edge_type[k] in active_types:
                u, v = edge_index[0, k], edge_index[1, k]
                if u < len(tickers): degree[u] += 1
                if v < len(tickers): degree[v] += 1
        node_sizes = [max(6, min(25, 4 + d * 0.3)) for i, d in enumerate(degree) if i in pos]
        
        fig_graph.add_trace(go.Scatter(
            x=node_x, y=node_y, mode='markers+text',
            marker=dict(size=node_sizes, color=node_colors, 
                        line=dict(width=1, color='rgba(255,255,255,0.3)')),
            text=node_labels, textposition="top center",
            textfont=dict(size=7, color='white'),
            hovertext=node_text, hoverinfo='text',
            name='Stocks', showlegend=False
        ))
        
        fig_graph.update_layout(
            template="plotly_dark",
            title=f"NASDAQ-100 Graph — {selected_gdate.strftime('%Y-%m-%d')} "
                  f"({n_total:,} edges)",
            showlegend=True,
            height=700,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_graph, use_container_width=True)
        
        # Sector legend
        st.markdown("**Node Colors = GICS Sector:**")
        legend_cols = st.columns(5)
        for i, (sector, color) in enumerate(SECTOR_COLORS.items()):
            if sector == "Unknown":
                continue
            col = legend_cols[i % 5]
            col.markdown(f'<span style="color:{color}">●</span> {sector}', unsafe_allow_html=True)
        
        # Edge count over time chart
        st.markdown("---")
        st.subheader("Graph Density Over Time")
        
        @st.cache_data
        def compute_edge_history(graph_file_paths):
            history = []
            for dstr, fpath in graph_file_paths[::5]:  # Sample every 5th day
                g = torch.load(str(fpath), weights_only=False)
                et = g['edge_type'].numpy()
                history.append({
                    'Date': dstr,
                    'Sector': int((et == 0).sum()),
                    'Supply Chain': int((et == 1).sum()),
                    'Correlation': int((et == 2).sum()),
                })
            return pd.DataFrame(history)
        
        edge_hist = compute_edge_history(graph_dates)
        
        fig_density = go.Figure()
        fig_density.add_trace(go.Scatter(
            x=edge_hist['Date'], y=edge_hist['Correlation'],
            name='Correlation', fill='tozeroy',
            line=dict(color='#ff6b6b', width=1.5)
        ))
        fig_density.add_trace(go.Scatter(
            x=edge_hist['Date'], y=edge_hist['Sector'],
            name='Sector', line=dict(color='#00d4ff', width=1, dash='dash')
        ))
        fig_density.add_trace(go.Scatter(
            x=edge_hist['Date'], y=edge_hist['Supply Chain'],
            name='Supply Chain', line=dict(color='#38bdf8', width=1, dash='dot')
        ))
        fig_density.update_layout(
            template="plotly_dark", height=350,
            title="Edge Count Over Time (sampled every 5 days)",
            xaxis_title="Date", yaxis_title="Number of Edges",
            hovermode="x unified"
        )
        st.plotly_chart(fig_density, use_container_width=True)
        
        st.caption("📌 Correlation edges expand during volatile regimes (HMM-detected) "
                   "as the threshold drops from 0.80 → 0.60, creating a denser graph.")

# ---- TAB 4: Explainability ----
with tab4:
    st.subheader("🔍 Model Explainability (GNN Edge Importance)")
    
    expl_path = Path("data/processed/explanations.json")
    if not expl_path.exists():
        st.warning("⚠️ No explanations found. Run `python -m scripts.generate_explanations` first.")
    else:
        import json
        with open(expl_path, "r") as f:
            explanations = json.load(f)
            
        avail_dates = sorted(list(explanations.keys()))
        
        c_ed, c_ei = st.columns([2, 3])
        with c_ed:
            selected_date = st.selectbox(
                "Select Trading Day",
                options=avail_dates,
                index=len(avail_dates) - 1,
                format_func=lambda x: str(x).split()[0]
            )
        
        day_expl = explanations[selected_date]
        longs = day_expl.get('long_picks', [])
        shorts = day_expl.get('short_picks', [])
        
        st.markdown(f"**Showing Explanations for: {str(selected_date).split()[0]}**")
        st.markdown("---")
        
        col_L, col_S = st.columns(2)
        
        with col_L:
            st.markdown("### 🟢 Top LONG Predictions")
            for pick in longs:
                ticker = pick['target_ticker']
                score = pick['target_score']
                st.markdown(f"#### **{ticker}** (Score: {score:.4f})")
                
                # Show top edges
                edges = pd.DataFrame(pick['top_edges'])
                if not edges.empty:
                    edges['Importance'] = edges['importance'].apply(lambda x: f"{x:.4f}")
                    edges['Edge'] = edges.apply(lambda row: f"{ticker} ← {row['source_ticker']}", axis=1)
                    
                    st.dataframe(
                        edges[['Edge', 'edge_type', 'Importance']].rename(columns={'edge_type': 'Type'}),
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.caption("No significant incoming edges found.")
                st.markdown("<br>", unsafe_allow_html=True)
                
        with col_S:
            st.markdown("### 🔴 Top SHORT Predictions")
            for pick in shorts:
                ticker = pick['target_ticker']
                score = pick['target_score']
                st.markdown(f"#### **{ticker}** (Score: {score:.4f})")
                
                # Show top edges
                edges = pd.DataFrame(pick['top_edges'])
                if not edges.empty:
                    edges['Importance'] = edges['importance'].apply(lambda x: f"{x:.4f}")
                    edges['Edge'] = edges.apply(lambda row: f"{ticker} ← {row['source_ticker']}", axis=1)
                    
                    st.dataframe(
                        edges[['Edge', 'edge_type', 'Importance']].rename(columns={'edge_type': 'Type'}),
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.caption("No significant incoming edges found.")
                st.markdown("<br>", unsafe_allow_html=True)

# ---- TAB 5: Experiments ----
with tab5:
    st.subheader("🧪 Experiment Tracking")
    st.markdown("""
    **Weights & Biases Integration**
    
    All training experiments are logged to W&B with:
    - Loss curves (rank loss, IC loss, turnover penalty)
    - Validation IC and RankIC per epoch per fold
    - Learning rate schedule
    - Hyperparameter configurations
    
    [Open W&B Dashboard →](https://wandb.ai) *(login required)*
    """)
    # Show tearsheet if available
    tearsheet = Path("dashboard/tearsheet.html")
    if tearsheet.exists():
        st.subheader("QuantStats Tearsheet")
        st.markdown(f"[Open Full Tearsheet →](file://{tearsheet.resolve()})")

st.markdown("---")
st.caption("ST-GNN Statistical Arbitrage Engine | "
           "GRU/Transformer Temporal + R-GAT Spatial | "
           "Purged Walk-Forward CV | Market-Neutral Long/Short")