# My Project

This project processes Excel, CSV, or JSON datasets, extracts links, removes duplicates, and uses a Hugging Face or OpenAI model to check snippets against ground truth data.

---

## Features

- Load datasets from CSV, Excel, or JSON files.
- Extract links from cells and remove duplicates safely.
- Compare numeric values and text snippets against ground truth.
- Supports Hugging Face models and optionally OpenAI API.
- Handles long text safely for models with token limits.

---

## Installation

1. Clone this repository:

```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

2. Make sure Python 3.10 or higher is installed.

3. Install the required packages:

```bash
pip install -r requirements.txt
```

> `requirements.txt` should include:
>
> ```
> pandas>=2.0.0
> streamlit>=1.28.0
> openpyxl>=3.1.2
> xlrd>=2.0.1
> transformers>=4.40.0
> torch>=2.0.0
> # Optional if using OpenAI API
> openai>=0.27.0
> # Optional for performance improvements
> accelerate
> ```

---

## Usage

### 1. Web Interface (Streamlit UI)

```bash
python -m streamlit run ui_app.py
```

1. Open the web page in your browser.
2. Upload your dataset (CSV, Excel, or JSON).
3. The app will automatically:
   - Extract links from the snippet column.
   - Remove duplicate links.
   - Compare numbers and text snippets against ground truth.
   - Fill the `need_script` column with `Yes` or `No`.
4. Progress is saved automatically every few rows, and a final Excel output file is generated.

### 2. Command-Line Interface (CLI)

```bash
python cli_app.py --file "<input-file-path>" --output "<output-file-path>"
```

- Replace `<input-file-path>` with the path to your dataset.
- Replace `<output-file-path>` with the desired path for the output file.
- The CLI will perform the same operations as the UI version.

---

## Notes

- Division by zero is safely handled when comparing numbers.
- For Hugging Face models, long text is split into chunks (200 words by default) to avoid exceeding the model's token limit. OpenAI models typically do not have this token limitation issue.
- Hugging Face models run on CPU by default; GPU can be enabled in the code.
- If using OpenAI API, make sure to set your `OPENAI_API_KEY` in the environment.

---

## License

MIT License
