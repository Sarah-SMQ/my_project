# utils.py
import pandas as pd
import ast
import re
import json

# Hugging Face
from transformers import pipeline

# Optional OpenAI support
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# ----------------- 1. Load file -----------------
def load_file(file):
    """Load CSV, Excel, or JSON into a DataFrame."""
    if hasattr(file, "name"):
        filename = file.name
        if filename.endswith(".csv"):
            return pd.read_csv(file)
        elif filename.endswith((".xlsx", ".xls")):
            return pd.read_excel(file, engine="openpyxl")
        elif filename.endswith(".json"):
            data = json.load(file)
            return pd.json_normalize(data)
        else:
            raise ValueError("Unsupported file type")
    else:
        if file.endswith(".csv"):
            return pd.read_csv(file)
        elif file.endswith((".xlsx", ".xls")):
            return pd.read_excel(file, engine="openpyxl")
        elif file.endswith(".json"):
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return pd.json_normalize(data)
        else:
            raise ValueError("Unsupported file type")

# ----------------- 2. Extract links -----------------
def extract_links_as_list(cell):
    """Convert cell content to a list of links if possible."""
    if pd.isna(cell):
        return []
    try:
        items = ast.literal_eval(str(cell))
        links = []
        for item in items:
            parts = str(item).split(" - ")
            if len(parts) >= 2:
                links.append(parts[-1].strip())
        return links
    except:
        return []

def extract_links_from_column(df, source_col="snippet", links_col="urls"):
    df[links_col] = df[source_col].apply(extract_links_as_list)
    return df

# ----------------- 3. Remove duplicate links -----------------
def remove_duplicate_links(cell):
    """Safely remove duplicate URLs inside a single cell."""
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []

    if isinstance(cell, list):
        flat_links = []
        for item in cell:
            if isinstance(item, list):
                flat_links.extend([str(i).strip() for i in item])
            else:
                flat_links.append(str(item).strip())
        return list(set(flat_links))

    if isinstance(cell, str):
        try:
            links = ast.literal_eval(cell)
            if isinstance(links, list):
                return remove_duplicate_links(links)
        except:
            parts = re.split(r"[,\-;]", cell)
            return list(set([p.strip() for p in parts if p.strip()]))

    return []

def remove_duplicates_from_column(df, links_col="urls"):
    df[links_col] = df[links_col].apply(remove_duplicate_links)
    return df

# ----------------- 4. Initialize model -----------------
def create_qa_model(model_name="google/flan-t5-large", device=-1):
    """Initialize QA model (Hugging Face or OpenAI)."""
    if OPENAI_AVAILABLE and model_name.startswith("gpt-"):
        def openai_model(prompt, max_new_tokens=20, **kwargs):
            response = openai.ChatCompletion.create(
                model=model_name,
                messages=[{"role":"user","content":prompt}],
                max_tokens=max_new_tokens
            )
            return [{"generated_text": response.choices[0].message["content"]}]
        return openai_model
    else:
        return pipeline("text2text-generation", model=model_name, device=device)

# ----------------- 5. Helper functions -----------------
def extract_numbers(text):
    """Extract numeric values (1,000 / $5B / 3.2M) as floats."""
    try:
        return [float(n.replace(',', '').replace('$','').replace('B','e9').replace('M','e6'))
                for n in re.findall(r'\d+\.?\d*B?M?', str(text))]
    except:
        return []

def chunk_text(text, max_tokens=200):
    """Split long text into smaller chunks to avoid model token limit."""
    words = str(text).split()
    return [" ".join(words[i:i+max_tokens]) for i in range(0, len(words), max_tokens)]

# ----------------- 6. Main check function -----------------
def check_snippet_equal(ground_truth, snippet, qa_model, exact_match=True, tolerance=0.05):
    """
    Compare ground truth against a snippet.
    Returns: Yes/No with reason.
    Works with Hugging Face or OpenAI models.
    """
    # --- Step 1: Compare numbers safely ---
    gt_numbers = extract_numbers(ground_truth)
    snippet_numbers = extract_numbers(snippet)
    numbers_match = False

    for gt in gt_numbers:
        if gt == 0:  # Avoid division by zero
            continue
        for sn in snippet_numbers:
            if abs(gt - sn) / abs(gt) <= tolerance:
                numbers_match = True
                break
        if numbers_match:
            break

    if gt_numbers and not numbers_match:
        return "Yes - numbers mismatch"

    # --- Step 2: Compare text using model with safe chunking ---
    chunks = chunk_text(snippet, max_tokens=200)  # Smaller chunks to avoid token errors
    text_match = False
    for chunk in chunks:
        prompt = f"Ground truth: {ground_truth}\nSnippet: {chunk}\nAnswer Yes/No only."
        try:
            result = qa_model(prompt, max_new_tokens=20)[0]["generated_text"]
        except Exception as e:
            return f"Error - {str(e)}"

        if "no" in result.lower():
            text_match = True
            break

    # --- Step 3: Final decision ---
    if numbers_match:
        return "No - numbers match"
    elif text_match:
        return "No - text match"
    else:
        return "Yes - text mismatch"
