import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(page_title="Crypto Dashboard", layout="wide")

st.title("Dashboard")


@st.cache_data(show_spinner=False)
def _load_sample_data(rows: int = 200) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "t": pd.date_range("2026-01-01", periods=rows, freq="H"),
            "price": pd.Series(range(rows)).astype(float).add(100).add(pd.Series(range(rows)).pow(1.01) / 50),
        }
    )
    df["ret"] = df["price"].pct_change().fillna(0.0)
    df["pnl"] = (1.0 + df["ret"]).cumprod().sub(1.0)
    return df


df = _load_sample_data()

scatter = px.scatter(df, x="t", y="price", title="Price (sample)")

fig_pnl = go.Figure()
fig_pnl.add_trace(go.Scatter(x=df["t"], y=df["pnl"], mode="lines", name="PnL"))
fig_pnl.update_layout(title="PnL (sample)", yaxis_tickformat=".2%")

# Use Streamlit's new width behavior (removes deprecation warning).
st.plotly_chart(scatter, width="stretch")
st.plotly_chart(fig_pnl, width="stretch")

