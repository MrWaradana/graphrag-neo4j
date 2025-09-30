import os
import pandas as pd
from neo4j import GraphDatabase
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.indexes import create_vector_index
from neo4j_graphrag.retrievers import VectorRetriever, VectorCypherRetriever, Text2CypherRetriever
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.schema import get_schema
from dotenv import load_dotenv

load_dotenv()
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


llm = OpenAILLM(model_name='gpt-4o', api_key=OPENAI_API_KEY)
embedder = OpenAIEmbeddings(api_key=OPENAI_API_KEY)

create_vector_index(driver, name="chunkEmbeddings",
                    label="Chunk",
                    embedding_property="embedding",
                    dimensions=1536, similarity_fn="cosine")

# result = get_schema(driver)

# query = "Apa restoran yang memiliki menu kopi?"

# schema = result  # Assuming 'result' from get_schema(driver) is the schema

# text2cypher_retriever = Text2CypherRetriever(
#     driver=driver,
#     llm=llm,
#     neo4j_schema=schema
# )
# cypher_query = text2cypher_retriever.get_search_results(query)
# print(cypher_query.metadata["cypher"])

# result = driver.execute_query(cypher_query.metadata["cypher"])
# print("Restoran dengan menu kopi:\n")
# for idx, record in enumerate(result.records, 1):
#     print(f"{idx}. {record['r.name']}")

# Initialize the retriever
retriever = VectorRetriever(
     driver,
     index_name="chunkEmbeddings",
     embedder=embedder,
     return_properties=["text"]
)
# 1. query = "Apa restoran yang memiliki menu kopi?"
# 2. 
# query = "Rekomendasikan restoran dengan menu ayam?"
# 3.
query = "Rekomendasikan restoran dengan menu jus?"

result = retriever.search(query_text=query, top_k=10)

result_table=pd.DataFrame([(item.metadata["score"], item.content[10:80], item.metadata['id']) for item in result.items],columns=['Score', 'Content', 'ID'])

rag = GraphRAG(llm=llm, retriever=retriever) 
print(rag.search(query).answer)

# company_risk_list_query = """
# WITH node
#  MATCH (node)-[:FROM_DOCUMENT]-(d:Document)-[:FILED]
# (c:Company)-[:FACES_RISK]-(rf:RiskFactor)
#  RETURN c.name AS company,  node.text AS context, 
# collect(DISTINCT r.name) AS risks
# """

# chunk_to_asset_manager_query = """
# WITH node
#  MATCH 
# (node)-[:FROM_DOCUMENT]-(doc:Document)-[:FILED]
# (company:Company)-[owns:OWNS]-(manager:AssetManager)
#  RETURN distinct company.name AS company, manager.managerName AS AssetManager, owns.shares AS shares order by shares desc
# """

# vector_cypher_retriever = VectorCypherRetriever(
#     driver=driver,
#     index_name='chunkEmbeddings',
#     embedder=embedder,
#     retrieval_query=chunk_to_asset_manager_query
# )

# result = vector_cypher_retriever.search(query_text=query, top_k=10)
# for item in result.items:
#     print(item.content[:100])

# result = GraphRAG(llm=llm,retriever=vector_cypher_retriever)


# query_text = "Which asset managers own the most shares in Apple?"
# print(rag.search(query_text=query_text).answer)

