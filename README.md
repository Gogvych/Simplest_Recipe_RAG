Simple Recipe RAG
This project is a simple Retrieval-Augmented Generation (RAG) system built with Streamlit and ChromaDB. It uses a Large Language Model (LLM) from Groq to answer user queries about recipes, retrieving information from a pre-built vector database.

Installation
To set up and run this project, you'll need to install the required Python packages and set up your environment.

Clone the repository (if applicable) and navigate to the project directory.

Install the dependencies from requirements.txt. You can create this file by listing the packages used in the scripts. Key packages include:

streamlit
chromadb
langchain-groq
pandas
python-dotenv

Set up your Groq API key:

Create a .env file in the root of your project directory.

Add your Groq API key to the file in the following format:

GROQ_API_KEY="your_api_key_here"
Place the dataset: Ensure you have a recipes.csv file in the project directory, as the scripts rely on it for data processing.

-----------------------------------------------------------------------------------

Usage
Follow these steps to prepare the data, build the database, and run the application.

Clean the data: Run the data_understanding.py script to drop rows with empty cells from recipes.csv and save the cleaned data to recipes_cleaned.csv.

python data_understanding.py
Convert data to ChromaDB: Run the convert_to_db.py script. This will read the recipes_cleaned.csv file and create a persistent ChromaDB collection in a ./chroma_db directory, populating it with the recipe data.

python convert_to_db.py
Launch the Streamlit app: Start the web application by running the app.py script with Streamlit.

streamlit run app.py
Your browser should automatically open the application. If not, open the local URL provided in your terminal (e.g., http://localhost:8501).

Interact with the app: Once the app is running, you can enter a query in the text box (e.g., "What can I make with chicken, tomatoes, and potatoes?") and click "Get Recipe Ideas" to get a response based on the recipes in the database.