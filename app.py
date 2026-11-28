import streamlit as st
st.set_page_config(layout="wide")
st.title("TOI Media Severity Explorer")
st.write("Run python run_all.py first if aggregates missing.")
try:
    import pandas as pd
    d = pd.read_parquet("app_data/agg_monthly.parquet") if __import__("pathlib").Path("app_data/agg_monthly.parquet").exists() else None
    if d is not None:
        st.line_chart(d.set_index("ym")["n_total"])
except Exception as e:
    st.error(str(e))
st.stop()
