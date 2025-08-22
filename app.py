import streamlit as st
import chromadb
from langchain_groq import ChatGroq
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain.chat_models import init_chat_model
from typing import List, Dict, Any, Optional
import os
from dotenv import load_dotenv
import re
import json

# Load environment variables
load_dotenv()

# Set up page config
st.set_page_config(
    page_title="Simple Recipe RAG",
    page_icon="🍲",
    layout="centered"
)

# Use st.cache_resource to initialize the RAG class and its components
# This ensures that Groq and ChromaDB connections are only created once
@st.cache_resource
def get_rag_system():
    """Initializes and returns the SimpleRecipeRAG instance."""
    return SimpleRecipeRAG()

class SimpleRecipeRAG:
    def __init__(self, persist_directory: str = "./chroma_db", collection_name: str = "my_data_collection"):
        """
        Simple RAG system that works with your existing ChromaDB setup.
        """
        # Connect to your existing ChromaDB
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_collection(collection_name)
        
        # Initialize Groq LLM - API key loaded automatically from environment
        self.llm = init_chat_model("llama3-8b-8192", model_provider="groq")
        
        # Create reranking prompt
        self.rerank_prompt = PromptTemplate(
            input_variables=["query", "documents"],
            template="""Given the user query and the following recipe documents, rank them by relevance and return only the top 3 most relevant ones.

User Query: {query}

Documents:
{documents}

Instructions:
- Select the 3 most relevant recipes based on the query
- Consider ingredient matches, cooking method, dish type
- Return only the selected documents, keep their original format
- Include the ID of each document in the format "ID: <id>"
- If fewer than 3 are relevant, return only the relevant ones

Selected Recipes:"""
        )
        
        # Create answer prompt
        self.answer_prompt = PromptTemplate(
            input_variables=["query", "context"],
            template="""You are a helpful cooking assistant. Answer the user's question using the provided recipe information.

Recipe Context:
{context}

User Question: {query}

Instructions:
- Give practical, helpful cooking advice
- ALWAYS mention specific recipes with their ACTUAL database IDs when relevant
- EXTRACT AND LIST the complete ingredients for each recipe mentioned
- INCLUDE the NER (Named Entity Recognition) ingredients for each recipe - these are the structured ingredient names found in the NER field
- Include specific quantities for each ingredient when available
- Include basic steps from each recipe
- If no recipes match exactly, say "There is nothing in my DB"
- Keep it conversational and easy to understand
- ALWAYS reference recipes by their actual database ID, not sequential numbers

Answer:"""
        )
        
        # Create chains
        self.rerank_chain = self.rerank_prompt | self.llm
        self.answer_chain = self.answer_prompt | self.llm
    
    def retrieve(self, query: str, k: int = 8) -> List[Dict]:
        """Retrieve recipes from ChromaDB using your existing setup."""
        results = self.collection.query(
            query_texts=[query],
            n_results=k
        )
        
        retrieved_docs = []
        if results['documents'] and results['documents'][0]:
            for i in range(len(results['documents'][0])):
                doc = {
                    'content': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'distance': results['distances'][0][i] if results['distances'] else None,
                    'id': results['ids'][0][i] if results['ids'] else None
                }
                retrieved_docs.append(doc)
        
        return retrieved_docs
    
    def extract_ids_from_response(self, response: str) -> List[str]:
        """Extract document IDs from LLM response."""
        return re.findall(r"ID:\s*([^\s\n]+)", response)
    
    def rerank(self, query: str, documents: List[Dict], top_k: int = 3) -> List[Dict]:
        """Rerank documents using LLM."""
        if len(documents) <= top_k:
            return documents
        
        # Format documents for reranking
        doc_text = "\n\n".join([
            f"Document ID: {doc['id']}\nContent: {doc['content']}" 
            for i, doc in enumerate(documents)
        ])
        
        try:
            # Get reranked results
            reranked_result = self.rerank_chain.invoke({
                "query": query,
                "documents": doc_text
            })
            
            # Handle different response types
            if hasattr(reranked_result, 'content'):
                reranked_text = reranked_result.content
            elif isinstance(reranked_result, dict) and 'text' in reranked_result:
                reranked_text = reranked_result['text']
            else:
                reranked_text = str(reranked_result)
            
            # Ensure we're working with a string
            if not isinstance(reranked_text, str):
                reranked_text = str(reranked_text)
            
            # Extract document IDs from LLM response
            selected_ids = self.extract_ids_from_response(reranked_text)
            selected_docs = [doc for doc in documents if doc["id"] in selected_ids]
            
            # If no IDs found, fall back to original order
            if not selected_docs:
                st.warning("No IDs extracted from reranking, using original order.")
                return documents[:top_k]
            
            return selected_docs
            
        except Exception as e:
            st.error(f"Reranking failed: {e}, using original order.")
            return documents[:top_k]
    
    def extract_ner_from_content(self, content: str) -> List[str]:
        """Extract NER ingredients from document content."""
        # Look for NER pattern in the content
        ner_match = re.search(r'NER:\s*(\[[^\]]*\])', content)
        if ner_match:
            try:
                ner_list = json.loads(ner_match.group(1))
                return ner_list if isinstance(ner_list, list) else []
            except:
                return []
        return []
    
    def answer_query(self, query: str, use_reranking: bool = True) -> Dict[str, Any]:
        """Full RAG pipeline: retrieve, rerank, generate answer."""
        
        # Step 1: Retrieve
        retrieved_docs = self.retrieve(query, k=8)
        
        if not retrieved_docs:
            return {
                "answer": "I couldn't find any relevant recipes in the database.",
                "sources": []
            }
        
        # Step 2: Rerank (optional)
        if use_reranking and len(retrieved_docs) > 3:
            final_docs = self.rerank(query, retrieved_docs, top_k=3)
        else:
            final_docs = retrieved_docs[:3]
        
        # Step 3: Generate answer
        context_parts = []
        for doc in final_docs:
            # Extract NER data from content
            ner_list = self.extract_ner_from_content(doc['content'])
            ner_info = f"\nNER Ingredients: {', '.join(ner_list)}" if ner_list else ""
            
            context_part = f"Recipe ID: {doc['id']}\nContent: {doc['content']}{ner_info}"
            context_parts.append(context_part)
        
        context = "\n\n".join(context_parts)
        
        try:
            answer_result = self.answer_chain.invoke({
                "query": query,
                "context": context
            })
            
            # Handle different response types
            if hasattr(answer_result, 'content'):
                answer = answer_result.content
            elif isinstance(answer_result, dict) and 'text' in answer_result:
                answer = answer_result['text']
            else:
                answer = str(answer_result)
            
            return {
                "answer": answer,
                "sources": final_docs
            }
            
        except Exception as e:
            return {
                "answer": f"Sorry, I encountered an error generating the response: {str(e)}",
                "sources": final_docs
            }
    
    def search_by_ingredients(self, ingredients: List[str]) -> Dict[str, Any]:
        """Search for recipes containing specific ingredients."""
        ingredient_query = ", ".join(ingredients)
        query = f"recipes with {ingredient_query}"
        return self.answer_query(query)
    
    def get_collection_stats(self) -> Dict[str, int]:
        """Get basic stats about your recipe collection."""
        return {
            "total_recipes": self.collection.count()
        }

# --- Streamlit UI Code ---
def main():
    st.title("👨‍🍳 Simple Recipe RAG")
    st.markdown("Ask me anything about recipes! I'll find them in the ChromaDB database and answer your questions.")

    # Initialize the RAG system
    rag = get_rag_system()

    # Get DB stats
    try:
        stats = rag.get_collection_stats()
        st.info(f"Connected to ChromaDB. Total recipes available: **{stats.get('total_recipes', 'N/A')}**")
    except Exception as e:
        st.error(f"Could not connect to the ChromaDB. Make sure the `./chroma_db` directory exists and is populated. Error: {e}")
        st.stop()

    # Create a text input for the user query
    user_query = st.text_input("Enter your question:", placeholder="e.g., What can I make with chicken, tomatoes, and potatoes?")

    # Add a button to submit the query
    if st.button("Get Recipe Ideas"):
        if user_query:
            # Add a spinner while the LLM is working
            with st.spinner("Searching and generating the answer..."):
                result = rag.answer_query(user_query)
            
            # Display the answer
            st.subheader("Answer:")
            st.write(result['answer'])
            
            # Display sources in an expander
            if result['sources']:
                with st.expander("Show Sources"):
                    for i, source in enumerate(result['sources']):
                        st.markdown(f"**Source {i+1}: Recipe ID `{source['id']}`**")
                        st.json(source)
        else:
            st.warning("Please enter a question to get a recipe.")

if __name__ == "__main__":
    main()