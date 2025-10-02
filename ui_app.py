# ui_main_advanced_fixed_v2.py
import streamlit as st
import pandas as pd
import os
from utils import load_file, extract_links_from_column, remove_duplicates_from_column
from utils import create_qa_model, check_snippet_equal

# ---------- Helpers ----------
def download_buttons(df, prefix="results"):
    """Create CSV and JSON download buttons."""
    csv_data = df.to_csv(index=False).encode('utf-8')
    json_data = df.to_json(orient="records", indent=4, force_ascii=False)
    st.download_button(f"Download CSV ({prefix})", csv_data, file_name=f"{prefix}.csv")
    st.download_button(f"Download JSON ({prefix})", json_data, file_name=f"{prefix}.json")

# ---------- Initialize session state ----------
if "df" not in st.session_state:
    st.session_state.df = None

# ---------- App ----------
st.title("Intelligent Data Flow")
st.info("Steps: Extract URLs → Remove Duplicates → Check Snippets. Supports user-defined models.")

# ---------- Step 0: File upload ----------
uploaded_file = st.file_uploader("Upload CSV, Excel, or JSON", type=['csv','xls','xlsx','json'])
if uploaded_file:
    if st.session_state.df is None:
        st.session_state.df = load_file(uploaded_file)
        st.success("File loaded ✅")
    df = st.session_state.df
    st.dataframe(df.head())

    # ---------- Step 1: Extract URLs ----------
    st.subheader("Step 1: Extract URLs")
    text_col = st.selectbox("Select text column for URL extraction", df.columns.tolist(), key="text_col_extract")
    if st.button("Extract URLs", key="extract_urls_btn"):
        df = extract_links_from_column(df, source_col=text_col, links_col="urls")
        st.session_state.df = df  # Update session
        st.success("URLs extracted ✅")
        st.dataframe(df.head())
        temp_file_step1 = "temp_urls.csv"
        df.to_csv(temp_file_step1, index=False, encoding='utf-8')
        st.info(f"Temporary file saved: {temp_file_step1}")
        download_buttons(df, prefix="urls_extracted")

    # ---------- Step 2: Remove Duplicate Links ----------
    st.subheader("Step 2: Remove Duplicate Links")
    links_col = st.selectbox(
        "Select column with URLs to deduplicate",
        df.columns.tolist(),
        index=df.columns.get_loc("urls") if "urls" in df.columns else 0,
        key="links_col_remove"
    )
    if st.button("Remove Duplicates", key="remove_duplicates_btn"):
        df = remove_duplicates_from_column(df, links_col=links_col)
        st.session_state.df = df
        st.success("Duplicate links removed ✅")
        st.dataframe(df.head())
        temp_file_step2 = "temp_duplicates.csv"
        df.to_csv(temp_file_step2, index=False, encoding='utf-8')
        st.info(f"Temporary file saved: {temp_file_step2}")
        download_buttons(df, prefix="duplicates_removed")

    # ---------- Step 3: Ground Truth Checker ----------
    st.subheader("Step 3: Ground Truth Snippet Checker")
    snippet_col = st.selectbox("Snippet column", df.columns.tolist(), index=0, key="snippet_col")
    ground_col = st.selectbox("Ground truth column", df.columns.tolist(), index=1, key="ground_col")

    # Model input
    model_name = st.text_input("Enter model name (HF or OpenAI, e.g., google/flan-t5-large or gpt-3.5-turbo):", value="google/flan-t5-large")
    device_choice = st.radio("Device (Hugging Face only)", ["CPU", "GPU"], index=0, key="device_choice")
    device = -1 if device_choice=="CPU" else 0

    batch_size = st.number_input("Batch size", min_value=1, value=20, key="batch_size")

    # Resume option
    resume = st.checkbox("Resume from last temporary file if exists", key="resume_checkbox")
    temp_file = "temp_need_script.csv"
    if resume and os.path.exists(temp_file):
        df = pd.read_csv(temp_file)
        st.session_state.df = df
        st.info(f"Resuming from {temp_file} ✅")

    if st.button("Check Snippets", key="check_snippets_btn"):
        st.info(f"Loading model {model_name} on {device_choice}...")
        qa_model = create_qa_model(model_name=model_name, device=device)
        st.success("Model loaded ✅")

        progress_bar = st.progress(0)
        total_rows = len(df)
        results = []

        for start in range(0, total_rows, batch_size):
            batch_df = df.iloc[start:start+batch_size].copy()
            # Apply check function
            batch_df['need_script'] = batch_df.apply(
                lambda row: check_snippet_equal(row[ground_col], row[snippet_col], qa_model),
                axis=1
            )
            results.append(batch_df)

            processed = min(start+batch_size, total_rows)
            progress_bar.progress(processed / total_rows)

            # Save temp file
            temp_batch = pd.concat(results)
            temp_batch.to_csv(temp_file, index=False, encoding='utf-8')
            st.write(f"Processed rows {start+1} to {processed} → temp saved: {temp_file}")

        df = pd.concat(results)
        st.session_state.df = df
        st.success("All snippets processed ✅")
        st.dataframe(df.head())
        download_buttons(df, prefix="need_script_checked")

        # Remove temp file
        if os.path.exists(temp_file):
            os.remove(temp_file)
            st.info(f"Temporary file {temp_file} removed after final save ✅")
