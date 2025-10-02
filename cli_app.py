# cli_main_advanced_final.py
import argparse
import os
import pandas as pd
from utils import load_file, extract_links_from_column, remove_duplicates_from_column
from utils import create_qa_model, check_snippet_equal

def process_pipeline(args):
    # -----------------------------
    # Temp files
    temp_links_file = "temp_links.csv"
    temp_dedup_file = "temp_dedup.csv"
    temp_need_script_file = "temp_need_script.csv"

    # -----------------------------
    # 1. Load file / Resume logic
    start_stage = "start"
    start_idx = 0

    if args.resume:
        if os.path.exists(temp_need_script_file):
            df = pd.read_csv(temp_need_script_file)
            start_stage = "need_script"
            start_idx = df['need_script'].notna().sum()
            print(f"Resuming from NEED_SCRIPT stage, row {start_idx+1}...")
        elif os.path.exists(temp_dedup_file):
            df = pd.read_csv(temp_dedup_file)
            start_stage = "dedup"
            print("Resuming from REMOVE DUPLICATES stage...")
        elif os.path.exists(temp_links_file):
            df = pd.read_csv(temp_links_file)
            start_stage = "links"
            print("Resuming from EXTRACT LINKS stage...")
        else:
            df = load_file(args.file)
            print("No temp files found. Starting from scratch...")
    else:
        df = load_file(args.file)
        print("Starting pipeline from scratch...")

    # -----------------------------
    # 2. Extract links
    if start_stage in ["start", "links"]:
        df = extract_links_from_column(df, source_col=args.snippet, links_col="urls")
        df.to_csv(temp_links_file, index=False, encoding="utf-8")
        print(f"Step 1: URLs extracted → saved to {temp_links_file}")
        start_stage = "links"

    # -----------------------------
    # 3. Remove duplicate links
    if start_stage in ["links", "dedup"]:
        df = remove_duplicates_from_column(df, links_col="urls")
        df.to_csv(temp_dedup_file, index=False, encoding="utf-8")
        print(f"Step 2: Duplicate links removed → saved to {temp_dedup_file}")
        start_stage = "dedup"

    # -----------------------------
    # 4. Initialize model
    device = -1 if args.device.upper() == "CPU" else 0
    qa_model = create_qa_model(model_name=args.model, device=device)
    if args.model.lower().startswith("gpt-"):
        print(f"OpenAI model '{args.model}' detected → device setting ignored")
    else:
        print(f"Hugging Face model '{args.model}' loaded on {args.device}")

    # -----------------------------
    # 5. Prepare need_script column
    if "need_script" not in df.columns:
        df["need_script"] = ""

    # -----------------------------
    # 6. Process need_script
    total_rows = len(df)
    batch_size = args.batch_size

    for start in range(start_idx, total_rows, batch_size):
        batch_df = df.iloc[start:start+batch_size].copy()
        for idx in batch_df.index:
            try:
                batch_df.at[idx, "need_script"] = check_snippet_equal(
                    batch_df.at[idx, args.ground],
                    batch_df.at[idx, args.snippet],
                    qa_model
                )
            except Exception as e:
                batch_df.at[idx, "need_script"] = f"Error - {e}"
            print(f"Row {idx+1}/{total_rows} → {batch_df.at[idx, 'need_script']}")

        # Save temp after batch
        df.update(batch_df)
        df.to_csv(temp_need_script_file, index=False, encoding="utf-8")
        print(f"Progress saved → {temp_need_script_file} (rows {start+1} to {start+len(batch_df)})")

    # -----------------------------
    # 7. Save final output
    output_file = args.output if args.output else "final_need_script.csv"
    df.to_csv(output_file, index=False, encoding="utf-8")
    print(f"Pipeline completed! Final output saved → {output_file}")

    # -----------------------------
    # 8. Clean up temp files
    for f in [temp_links_file, temp_dedup_file, temp_need_script_file]:
        if os.path.exists(f):
            os.remove(f)
            print(f"Temporary file removed → {f}")

# -----------------------------
# CLI arguments
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full Pipeline: Extract Links → Dedup → Need Script")
    parser.add_argument("--file", required=True, help="CSV, Excel, or JSON input file")
    parser.add_argument("--snippet", default="snippet", help="Column name for snippets")
    parser.add_argument("--ground", default="ground_truth", help="Column name for ground truth")
    parser.add_argument("--output", help="Path to save final output")
    parser.add_argument("--batch_size", type=int, default=20, help="Batch size for saving progress")
    parser.add_argument("--resume", action="store_true", help="Resume from last temp file if exists")
    parser.add_argument("--device", default="CPU", choices=["CPU","GPU"], help="Device for Hugging Face model")
    parser.add_argument("--model", default="google/flan-t5-large", help="Model name (Hugging Face or OpenAI)")
    args = parser.parse_args()

    process_pipeline(args)
