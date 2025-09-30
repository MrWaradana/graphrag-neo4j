from neo4j import GraphDatabase
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.indexes import create_vector_index
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.generation.prompts import ERExtractionTemplate
from dotenv import load_dotenv
import os, time, asyncio, glob, csv


load_dotenv()
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

llm = OpenAILLM(model_name="gpt-4o", api_key=OPENAI_API_KEY)
dimensions = 1536
embedder = OpenAIEmbeddings(api_key=OPENAI_API_KEY)

entities = [
    {"label": "Executive", "properties": [{"name": "name", "type": "STRING"}]},
    {"label": "Product", "properties": [{"name": "name", "type": "STRING"}]},
    {"label": "FinancialMetric", "properties": [{"name": "name", "type": "STRING"}]},
    {"label": "RiskFactor", "properties": [{"name": "name", "type": "STRING"}]},
    {"label": "StockType", "properties": [{"name": "name", "type": "STRING"}]},
    {"label": "Transaction", "properties": [{"name": "name", "type": "STRING"}]},
    {"label": "TimePeriod", "properties": [{"name": "name", "type": "STRING"}]},
    {"label": "Company", "properties": [{"name": "name", "type": "STRING"}]}
]

relations = [
    {"label": "HAS_METRIC", "source": "Company", "target": "FinancialMetric"},
    {"label": "FACES_RISK", "source": "Company", "target": "RiskFactor"},
    {"label": "ISSUED_STOCK", "source": "Company", "target": "StockType"},
    {"label": "MENTIONS", "source": "Company", "target": "Product"}
]

pipeline = SimpleKGPipeline(
 driver=driver,
 llm=llm,
 embedder=embedder,
 entities=entities,
 relations=relations,
 enforce_schema="STRICT"
)

async def run_pipeline_on_file(file_path, pipeline):
    await pipeline.run_async(pdf_path=file_path)

for pdf_file in pdf_files:
    asyncio.run(run_pipeline_on_file(pdf_file, pipeline))


create_vector_index(driver, name="chunkEmbeddings",
                    label="Chunk",
                    embedding_property="embedding",
                    dimensions=1536, similarity_fn="cosine")