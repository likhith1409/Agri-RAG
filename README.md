<div align="center">
  <img src="https://github.com/user-attachments/assets/d1843d85-ae3c-4c47-bcc6-14cedc626df8" alt="Project Banner" style="width: 100%;">
  <h1>Agri-RAG: Multimodal RAG System for Agricultural Document Analysis</h1>
  <p>
    <b>A powerful tool for analyzing agricultural documents with text and images.</b>
  </p>
  <p>
    <a href="#features">Features</a> •
    <a href="#tech-stack">Tech Stack</a> •
    <a href="#project-structure">Project Structure</a> •
    <a href="#setup-and-installation">Setup</a> •
    <a href="#usage">Usage</a> •
    <a href="#how-it-works">How It Works</a> •
    <a href="#troubleshooting">Troubleshooting</a> •
    <a href="#contributing">Contributing</a> •
    <a href="#license">License</a>
  </p>
</div>

---

<div align="center">
  <img src="https://github.com/user-attachments/assets/d1843d85-ae3c-4c47-bcc6-14cedc626df8" alt="UI GIF" style="width: 100%;">
</div>

## Features

-   **Intuitive Web Interface**: A clean and simple UI for easy interaction.
-   **Handles Text and Images**: Processes both text and images from PDF documents.
-   **Smart Search**: Uses advanced models to find the most relevant information.
-   **AI-Powered Answers**: Integrates with NVIDIA NIM to provide high-quality answers.
-   **Saves Your Chats**: Keeps a history of your conversations for future reference.

## Tech Stack

-   **Backend**: FastAPI
-   **Frontend**: HTML, CSS, JavaScript, Jinja2
-   **PDFs**: PyMuPDF
-   **Text Processing**: LangChain
-   **Embeddings**: Sentence-Transformers & OpenAI CLIP
-   **Database**: Qdrant Cloud
-   **Language Model**: NVIDIA NIM
-   **Language**: Python

## Project Structure

```
.
├── assets/
├── history/
├── pdfs-data/
├── templates/
├── .env
├── app.py
├── ingest.py
└── requirements.txt
```

-   `app.py`: Runs the web application.
-   `ingest.py`: Processes your PDFs.
-   `requirements.txt`: Lists the required libraries.
-   `.env`: Stores your API keys.
-   `pdfs-data/`: Where you put your PDF files.
-   `templates/`: Contains the HTML for the UI.
-   `assets/`: Holds static files like logos.
-   `history/`: Stores your chat history.

## Setup and Installation

1.  **Clone the Repo**:
    ```bash
    git clone https://github.com/likhith1409/Agri-RAG.git
    cd Agri-RAG
    ```

2.  **Add Your API Keys**:
    Create a `.env` file and add your keys:
    ```
    QDRANT_URL="YOUR_QDRANT_URL"
    QDRANT_API_KEY="YOUR_QDRANT_API_KEY"
    NVIDIA_API_KEY="YOUR_NVIDIA_API_KEY"
    ```

3.  **Install the Libraries**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Process Your PDFs

Put your PDFs in the `pdfs-data` folder and run:
```bash
python ingest.py
```
This can take a while, so be patient!

### 2. Start the App

Once the ingestion is done, run:
```bash
uvicorn app:app --reload
```
Open `http://127.0.0.1:8000` in your browser to start using the app.

## How It Works

1.  **Ingestion**: The `ingest.py` script reads your PDFs, extracts text and images, and stores them in the Qdrant database.
2.  **Query**: You ask a question in the web app.
3.  **Search**: The app searches the database for the most relevant text and images.
4.  **Prompt**: The retrieved information is used to create a prompt for the language model.
5.  **Answer**: The language model generates an answer based on the prompt.
6.  **Display**: The answer is displayed in the web app.

## Troubleshooting

- **Problem:** The `ingest.py` script fails with a memory error.
- **Solution:** Lower the `BATCH_SIZE` in `ingest.py` to 8 or 4.

- **Problem:** Images are not displaying correctly.
- **Solution:** Make sure `PDF_DIRECTORY` in `app.py` is set correctly.

## Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for more details.
