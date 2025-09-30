import os
import pandas as pd
from neo4j import GraphDatabase, Driver
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.indexes import create_vector_index
from neo4j_graphrag.retrievers import VectorRetriever
from neo4j_graphrag.generation import GraphRAG
from dotenv import load_dotenv
from tqdm import tqdm # Menambahkan progress bar untuk proses yang panjang

# --- Konfigurasi dan Konstanta ---
load_dotenv()
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

GPT_MODEL = 'gpt-4o'
VECTOR_INDEX_NAME = "chunkEmbeddings"
VECTOR_LABEL = "Chunk"
VECTOR_PROPERTY = "embedding"
VECTOR_DIMENSIONS = 1536
# Ganti 'content' dengan nama properti yang benar dari database Anda
CHUNK_CONTENT_PROPERTY = 'content' 

def setup_services() -> tuple[Driver, OpenAILLM, OpenAIEmbeddings]:
    """Inisialisasi dan koneksi ke semua layanan eksternal (Neo4j, OpenAI)."""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    llm = OpenAILLM(model_name=GPT_MODEL, api_key=OPENAI_API_KEY)
    embedder = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
    print("✅ Koneksi ke Neo4j dan layanan OpenAI berhasil dibuat.")
    return driver, llm, embedder

def ensure_vector_index(driver: Driver):
    """Membuat vector index di Neo4j jika belum ada."""
    try:
        create_vector_index(
            driver,
            name=VECTOR_INDEX_NAME,
            label=VECTOR_LABEL,
            embedding_property=VECTOR_PROPERTY,
            dimensions=VECTOR_DIMENSIONS,
            similarity_fn="cosine"
        )
        print(f"✅ Vector index '{VECTOR_INDEX_NAME}' berhasil dibuat atau sudah ada.")
    except Exception as e:
        print(f"⚠️ Gagal membuat vector index: {e}")

def get_evaluation_queries() -> list[str]:
    """Mengembalikan daftar 30 query untuk evaluasi."""
    return [
        "Cari informasi tentang restoran KOFIND.",
        "Restoran apa saja yang menjual menu sate?",
        "Apakah Mie Ayam Pak Budi memiliki sertifikat halal?",
        "Tampilkan semua menu yang tersedia di restoran Mie Pedas Bu Rini.",
        "Di mana alamat lengkap restoran KOFIND?",
        "Rekomendasikan restoran di Surabaya Timur yang punya menu nasi goreng.",
        "Saya mau makan bakso di daerah Jambangan dengan budget di bawah Rp 30.000.",
        "Temukan tempat makan dengan rating di atas 4.5 yang menyediakan layanan dine-in.",
        "Tunjukkan restoran seafood di Surabaya yang memiliki lebih dari 100 ulasan.",
        "Cari menu kopi halal yang harganya kurang dari Rp 20.000.",
        "Restoran mana di Surabaya yang merupakan binaan dari ITS?",
        "Adakah tempat makan di dekat Kebonsari yang menunya cocok untuk sarapan?",
        "Antara KOFIND dan Mie Pedas Bu Rini, mana yang ratingnya lebih tinggi?",
        "Saya ingin makan siang bersama keluarga. Rekomendasikan tempat yang nyaman dan halal di Surabaya Pusat.",
        "Tempat ngopi yang suasananya tenang untuk kerja di mana ya?",
        "Berikan saya 3 pilihan restoran halal terbaik untuk makan malam.",
        "Saya tidak terlalu suka makanan pedas, ada saran saya harus makan apa?",
        "Jelaskan mengapa sebuah restoran bisa mendapatkan sertifikat Halal dari BPJPH.",
        "Menu apa yang paling direkomendasikan di restoran dengan ulasan terbanyak di Surabaya?",
        "Apakah ada restoran yang menjual sate babi?",
        "Rekomendasi restoran halal di Bandung.",
        "Saya mau makan.",
        "Restoran paling murah.",
        "Cari restoran yang tidak punya area parkir.",
        "Mengapa kamu merekomendasikan Mie Pedas Bu Rini?",
        "Berdasarkan data apa kamu menyatakan KOFIND memiliki rating 4.9?",
        "Apa yang membuat menu di sebuah restoran dianggap halal?",
        "Berikan saya rekomendasi dan jelaskan detail sertifikat halalnya.",
        "Restoran A ratingnya 4.8 dari 50 review, Restoran B ratingnya 4.6 dari 500 review. Mana yang lebih baik?",
        "Saya lihat KOFIND ada di daftar. Ceritakan lebih detail tentang restoran itu."
    ]
    
def run_full_evaluation_and_save(driver: Driver, llm: OpenAILLM, embedder: OpenAIEmbeddings):
    """
    Menjalankan semua query evaluasi, mengumpulkan hasil, dan menyimpannya ke file.
    """
    queries = get_evaluation_queries()
    results = []

    print(f"\n🚀 Memulai evaluasi untuk {len(queries)} query...")
    
    # Inisialisasi retriever dan RAG chain sekali saja
    retriever = VectorRetriever(
        driver,
        index_name=VECTOR_INDEX_NAME,
        embedder=embedder,
        # INI ADALAH PERBAIKANNYA: ganti 'text' dengan nama properti yang benar
        return_properties=[CHUNK_CONTENT_PROPERTY] 
    )
    rag_chain = GraphRAG(llm=llm, retriever=retriever)
    
    # Loop melalui semua query dengan progress bar
    for query in tqdm(queries, desc="Mengevaluasi Queries"):
        try:
            # Dapatkan hasil retrieval
            search_results = retriever.search(query_text=query, top_k=3)
            retrieved_content = "\n---\n".join([item.content for item in search_results.items])
            
            # Dapatkan jawaban dari RAG
            rag_answer = rag_chain.search(query).answer
            
            # Tambahkan ke daftar hasil
            results.append({
                "query": query,
                "retrieved_content_preview": retrieved_content[:250] + "...", # Ambil preview
                "rag_answer": rag_answer
            })
        except Exception as e:
            results.append({
                "query": query,
                "retrieved_content_preview": "ERROR",
                "rag_answer": f"Terjadi error: {e}"
            })

    print("\n✅ Evaluasi selesai. Menyimpan hasil...")
    
    # Konversi hasil ke DataFrame pandas
    df = pd.DataFrame(results)
    
    # Simpan ke CSV
    csv_path = "evaluation_results.csv"
    df.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"✅ Hasil berhasil disimpan ke: {csv_path}")
    
    # Simpan ke Markdown
    md_path = "evaluation_results.md"
    df.to_markdown(md_path, index=False)
    print(f"✅ Hasil berhasil disimpan ke: {md_path}")


def main():
    """Fungsi utama untuk menjalankan alur kerja."""
    driver, llm, embedder = setup_services()
    try:
        ensure_vector_index(driver)
        run_full_evaluation_and_save(driver, llm, embedder)
    finally:
        driver.close()
        print("\n✅ Koneksi ke Neo4j ditutup.")

if __name__ == "__main__":
    main()