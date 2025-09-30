import os
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    answer_correctness,
    context_precision, # <-- METRIK BARU
    context_recall,    # <-- METRIK BARU
)
from dotenv import load_dotenv
import ast

# --- Konfigurasi ---
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

def parse_contexts(text: str) -> list[str]:
    """Mem-parsing kolom 'retrieved_content_preview'."""
    if not isinstance(text, str):
        return []
    contexts = []
    parts = text.split('\n---\n')
    for part in parts:
        try:
            dict_part = ast.literal_eval(part.strip())
            if 'content' in dict_part:
                contexts.append(dict_part['content'])
        except (ValueError, SyntaxError):
            contexts.append(part)
    return contexts

def run_and_analyze_ragas(df: pd.DataFrame, ground_truth: dict):
    """Menjalankan evaluasi RAGAS lengkap dan membuat summary."""
    df['question'] = df['query']
    df['answer'] = df['rag_answer']
    df['contexts'] = df['retrieved_content_preview'].apply(parse_contexts)
    df['ground_truth'] = df['question'].map(lambda q: ground_truth.get(q, {}).get('answer'))
    
    eval_df = df.dropna(subset=['ground_truth', 'answer', 'contexts'])
    if eval_df.empty:
        print("⚠️  Tidak ada data evaluasi yang valid.")
        return

    dataset = Dataset.from_pandas(eval_df)
    
    # Menambahkan metrik context_precision dan context_recall
    metrics = [
        faithfulness,
        answer_relevancy,
        answer_correctness,
        context_precision,
        context_recall,
    ]
    
    print("\n🚀 Starting complete evaluation with RAGAS... (This will take some time)")
    result = evaluate(dataset, metrics=metrics)
    print("✅ RAGAS evaluation complete!")
    
    results_df = result.to_pandas()
    results_df.to_csv("ragas_detailed_results.csv", index=False, encoding='utf-8')
    print("   - Detailed evaluation results saved to 'ragas_detailed_results.csv'")

    # Membuat summary dengan semua 5 metrik
    summary_data = {
        "Metric": [
            "Context Precision", 
            "Context Recall", 
            "Faithfulness", 
            "Answer Relevancy", 
            "Answer Correctness"
        ],
        "Average Score": [
            results_df['context_precision'].mean(),
            results_df['context_recall'].mean(),
            results_df['faithfulness'].mean(),
            results_df['answer_relevancy'].mean(),
            results_df['answer_correctness'].mean()
        ]
    }
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv("ragas_summary_results.csv", index=False, encoding='utf-8')
    summary_df.to_markdown("ragas_summary_results.md", index=False)
    print("   - Summary of average scores saved to 'ragas_summary_results.csv' and '.md'")
    
    print("\n--- Summary Rata-Rata Skor ---")
    print(summary_df.to_markdown(index=False))

def main():
    """Fungsi utama untuk memuat data dan menjalankan semua evaluasi."""
    try:
        df = pd.read_csv("evaluation_results.csv")
    except FileNotFoundError:
        print("❌ Error: File 'evaluation_results.csv' not found.")
        return

    ground_truth_df = pd.read_csv("ground_truth.csv")
    ground_truth_data = dict(zip(ground_truth_df['question'], ground_truth_df.to_dict(orient='records')))
    run_and_analyze_ragas(df, ground_truth_data)

if __name__ == "__main__":
    main()