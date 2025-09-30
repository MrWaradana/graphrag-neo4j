import os
import openai
from dotenv import load_dotenv
from neo4j import GraphDatabase, Driver
from langchain.text_splitter import RecursiveCharacterTextSplitter

# --- Konfigurasi ---
load_dotenv()
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Inisialisasi OpenAI client
openai.api_key = OPENAI_API_KEY

def get_text_embedding(text: str) -> list[float]:
    """Mendapatkan vector embedding dari teks menggunakan OpenAI."""
    response = openai.embeddings.create(
        input=text,
        model="text-embedding-ada-002" # Model embedding yang umum digunakan
    )
    return response.data[0].embedding

def create_chunks_and_embeddings(driver: Driver):
    """
    Mengambil data dari Neo4j, membuat chunks, mendapatkan embeddings,
    dan menyimpannya kembali ke Neo4j sebagai node :Chunk.
    """
    
    # 1. Query untuk mengambil data teks dari node yang sudah ada
    # Menggabungkan nama restoran, alamat, dan nama-nama menunya menjadi satu teks.
    cypher_query_get_data = """
    MATCH (r:Restaurant)
    OPTIONAL MATCH (r)<-[:AVAILABLE_IN]-(m:Menu)
    RETURN r.id AS restaurantId, 
           r.name + ' beralamat di ' + r.address AS text, 
           COLLECT(m.name) AS menus
    """

    # 2. Inisialisasi text splitter dari LangChain
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
    )
    
    print("🚀 Memulai proses chunking dan embedding...")
    with driver.session(database="neo4j") as session:
        # Hapus chunk lama agar tidak duplikat jika script dijalankan lagi
        print("   - Menghapus node :Chunk lama...")
        session.run("MATCH (c:Chunk) DETACH DELETE c")

        # Ambil data dari database
        results = session.run(cypher_query_get_data)
        
        chunk_count = 0
        for record in results:
            restaurant_id = record["restaurantId"]
            # Gabungkan teks utama dengan daftar menu
            full_text = record["text"] + ". Menu yang tersedia antara lain: " + ", ".join(record["menus"])
            
            # Buat chunks dari teks
            chunks = text_splitter.split_text(full_text)
            
            # Proses setiap chunk
            for i, chunk_text in enumerate(chunks):
                print(f"   - Membuat embedding untuk chunk {i+1} dari restoran {record['restaurantId']}")
                # Dapatkan embedding untuk chunk
                embedding = get_text_embedding(chunk_text)
                
                # Simpan chunk dan embedding ke Neo4j
                cypher_query_create_chunk = """
                MATCH (r:Restaurant {id: $restaurantId})
                CREATE (c:Chunk {
                    id: $chunkId,
                    content: $text,
                    embedding: $embedding
                })
                CREATE (r)-[:HAS_CHUNK]->(c)
                """
                session.run(cypher_query_create_chunk, 
                            restaurantId=restaurant_id, 
                            chunkId=f"{restaurant_id}-chunk-{i}",
                            text=chunk_text, 
                            embedding=embedding)
                chunk_count += 1

    print(f"\n✅ Proses selesai! Berhasil membuat {chunk_count} node :Chunk.")

# --- Main execution ---
if __name__ == "__main__":
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    create_chunks_and_embeddings(driver)
    driver.close()