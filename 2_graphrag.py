import os
import pandas as pd
from neo4j import GraphDatabase, Driver
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.indexes import create_vector_index
from neo4j_graphrag.retrievers import VectorRetriever, Text2CypherRetriever
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.schema import get_schema
from dotenv import load_dotenv

# --- Konfigurasi dan Konstanta ---
# Mengelompokkan semua konfigurasi di satu tempat agar mudah diubah.
load_dotenv()
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

GPT_MODEL = 'gpt-4o'
EMBEDDING_MODEL = 'text-embedding-ada-002' # Contoh, sesuaikan jika perlu
VECTOR_INDEX_NAME = "chunkEmbeddings"
VECTOR_LABEL = "Chunk"
VECTOR_PROPERTY = "embedding"
VECTOR_DIMENSIONS = 1536

def setup_services() -> tuple[Driver, OpenAILLM, OpenAIEmbeddings]:
    """
    Inisialisasi dan koneksi ke semua layanan eksternal (Neo4j, OpenAI).
    """
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    llm = OpenAILLM(model_name=GPT_MODEL, api_key=OPENAI_API_KEY)
    embedder = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
    print("✅ Koneksi ke Neo4j dan layanan OpenAI berhasil dibuat.")
    return driver, llm, embedder

def ensure_vector_index(driver: Driver):
    """
    Membuat vector index di Neo4j jika belum ada.
    """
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

def perform_vector_retrieval_rag(driver: Driver, llm: OpenAILLM, embedder: OpenAIEmbeddings, query: str):
    """
    Menjalankan pencarian berbasis vector similarity dan menghasilkan jawaban dengan RAG.
    """
    print(f"\n🚀 Menjalankan Vector Retrieval RAG untuk query: '{query}'")
    
    # Inisialisasi retriever
    retriever = VectorRetriever(
        driver,
        index_name=VECTOR_INDEX_NAME,
        embedder=embedder,
        return_properties=["text"]
    )
    
    # Cari dokumen relevan
    search_results = retriever.search(query_text=query, top_k=5)
    
    # Tampilkan hasil retrieval dalam bentuk tabel untuk debugging
    result_table = pd.DataFrame(
        [(item.metadata["score"], item.content, item.metadata['id']) for item in search_results.items],
        columns=['Score', 'Content', 'ID']
    )
    print("\n--- Hasil Retrieval (Top 5) ---")
    print(result_table)
    
    # Gunakan GraphRAG untuk menghasilkan jawaban dari hasil retrieval
    rag_chain = GraphRAG(llm=llm, retriever=retriever)
    response = rag_chain.search(query)
    
    print("\n--- Jawaban dari GraphRAG ---")
    print(response.answer)
    print("-" * 30)

def perform_text_to_cypher(driver: Driver, llm: OpenAILLM, query: str):
    """
    Mengubah query bahasa natural menjadi Cypher, lalu menjalankannya.
    """
    print(f"\n🚀 Menjalankan Text2Cypher untuk query: '{query}'")
    
    # Ambil skema database
    schema = get_schema(driver)
    
    # Inisialisasi retriever
    text2cypher_retriever = Text2CypherRetriever(
        driver=driver,
        llm=llm,
        neo4j_schema=schema
    )
    
    # Dapatkan query Cypher
    cypher_result = text2cypher_retriever.get_search_results(query)
    cypher_query = cypher_result.metadata.get("cypher")
    
    if not cypher_query:
        print("⚠️ Gagal menghasilkan query Cypher.")
        return
        
    print("\n--- Query Cypher yang Dihasilkan ---")
    print(cypher_query)
    
    # Eksekusi query Cypher
    with driver.session() as session:
        result = session.run(cypher_query)
        records = list(result)
        
    print("\n--- Hasil Eksekusi Cypher ---")
    if not records:
        print("Tidak ada hasil yang ditemukan.")
    else:
        # Menampilkan hasil dalam format yang lebih umum
        df = pd.DataFrame([r.data() for r in records])
        print(df)
    print("-" * 30)


def main():
    """
    Fungsi utama untuk menjalankan alur kerja.
    """
    driver, llm, embedder = setup_services()
    
    try:
        # Pastikan vector index sudah ada
        ensure_vector_index(driver)
        
        # --- PILIH DAN JALANKAN TUGAS YANG DIINGINKAN ---
        
        # Contoh 1: Menjalankan RAG dengan Vector Retriever
        # Ini adalah metode utama yang aktif di kode Anda sebelumnya.
        queries_for_vector_rag = [
            "Apa restoran yang memiliki menu kopi?",
            "Rekomendasikan restoran dengan menu ayam?",
            "Rekomendasikan restoran dengan menu jus?"
        ]
        for q in queries_for_vector_rag:
            perform_vector_retrieval_rag(driver, llm, embedder, q)
            
        # Contoh 2: Menjalankan Text to Cypher
        # (Uncomment baris di bawah ini untuk menjalankannya)
        # query_for_cypher = "restoran apa saja yang punya menu kopi?"
        # perform_text_to_cypher(driver, llm, query_for_cypher)

    finally:
        # Pastikan koneksi driver selalu ditutup
        driver.close()
        print("\n✅ Koneksi ke Neo4j ditutup.")

if __name__ == "__main__":
    main()