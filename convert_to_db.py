# This code converts tabular data into ChromaDB vector space collection

import pandas as pd
import chromadb
from typing import Dict, Any, Optional

def convert_to_chroma_compatible_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Converts a dictionary to a ChromaDB-compatible metadata dictionary.
    
    This function handles common data types that ChromaDB doesn't support
    natively in its metadata and converts them to strings.
    """
    cleaned_metadata = {}
    for key, value in metadata.items():
        key_str = str(key)
        
        if isinstance(value, (str, int, float, bool)):
            cleaned_metadata[key_str] = value
        else:
            cleaned_metadata[key_str] = str(value)
            
    return cleaned_metadata

# -----------------------------------------------------------------------------

def dataframe_to_chroma(
    df: pd.DataFrame, 
    collection_name: str, 
    id_column: Optional[str] = None,
    persist_directory: str = "./chroma_db"
) -> chromadb.Collection:
    """
    Converts a pandas DataFrame to a ChromaDB collection using a robust
    data type conversion for metadata.

    Args:
        df (pd.DataFrame): The input DataFrame.
        collection_name (str): The name for the ChromaDB collection.
        id_column (str, optional): The name of a unique column to use as IDs. 
                                   If None, integer indices will be used.
        persist_directory (str, optional): Directory to persist the ChromaDB database.
                                           Defaults to "./chroma_db".

    Returns:
        chromadb.Collection: The created ChromaDB collection object.
    """
    # Initialize the persistent ChromaDB client
    client = chromadb.PersistentClient(path=persist_directory)

    collection = client.get_or_create_collection(name=collection_name)

    ids = []
    documents = []
    metadatas = []
    
    for index, row in df.iterrows():
        doc_string = ", ".join([f"{col}: {row[col]}" for col in df.columns])
        documents.append(doc_string)

        chroma_metadata = convert_to_chroma_compatible_metadata(row.to_dict())
        metadatas.append(chroma_metadata)

        if id_column and id_column in row:
            ids.append(str(row[id_column]))
        else:
            ids.append(str(index))

    batch_size = 100
    for i in range(0, len(ids), batch_size):
        batch_ids = ids[i:i + batch_size]
        batch_metadatas = metadatas[i:i + batch_size]
        batch_documents = documents[i:i + batch_size]

        collection.add(
            metadatas=batch_metadatas,
            documents=batch_documents,
            ids=batch_ids
        )
    
    return collection

# -------------------------------------------------------------------------------

# Define the file path.
file_path = 'recipes_cleaned.csv'

# Read the CSV file into a pandas DataFrame
df = pd.read_csv(file_path)

# Call the main function to perform the conversion
my_chroma_collection = dataframe_to_chroma(
    df=df,
    collection_name='my_data_collection',
    #id_column='unique_id', 
    #persist_directory='./my_database' 
)

# Using the collection
results = my_chroma_collection.query(
    query_texts=["butter, milk"],
    n_results=2
)

print(results)