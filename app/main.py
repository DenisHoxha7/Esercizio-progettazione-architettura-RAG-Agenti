import os, io, numpy as np, faiss, pdfplumber, json
from fastapi import FastAPI, UploadFile, File, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()
templates = Jinja2Templates(directory="app/templates")

# Percorsi per la persistenza
INDEX_PATH = "app/data/vector_index.bin"
METADATA_PATH = "app/data/metadata.json"

# Inizializzazione AI
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL_NAME = "llama-3.1-8b-instant"

# --- LOGICA DI CARICAMENTO ALL'AVVIO ---
if os.path.exists(INDEX_PATH) and os.path.exists(METADATA_PATH):
    print("--- [SISTEMA] Caricamento database esistente da disco...")
    index = faiss.read_index(INDEX_PATH)
    with open(METADATA_PATH, "r") as f:
        knowledge_base = json.load(f)
else:
    print("--- [SISTEMA] Nessun database trovato. Inizializzazione nuovo archivio...")
    index = faiss.IndexFlatL2(384)
    knowledge_base = []

def save_to_disk():
    """Salva l'indice vettoriale e i metadati su file"""
    faiss.write_index(index, INDEX_PATH)
    with open(METADATA_PATH, "w") as f:
        json.dump(knowledge_base, f)
    print("--- [STORAGE] Dati salvati permanentemente su disco.")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
def upload(file: UploadFile = File(...)):
    try:
        # 1. Leggi e salva fisicamente il file PDF
        file_path = f"app/uploads/{file.filename}"
        content_bytes = file.file.read()
        with open(file_path, "wb") as f:
            f.write(content_bytes)

        # 2. Estrazione testo
        text_content = ""
        with pdfplumber.open(io.BytesIO(content_bytes)) as pdf:
            for page in pdf.pages:
                text_content += (page.extract_text() or "") + "\n"

        # 3. Agente Parser (Groq)
        prompt = (
            "Estrai dal CV: 1) Skill tecniche. 2) Sede di lavoro (Città). "
            "Rispondi SOLO in JSON: {\"skills\": \"...\", \"location\": \"...\"}"
            f"\n\nTesto:\n{text_content[:2000]}"
        )
        res = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}], 
            model=MODEL_NAME, 
            response_format={"type": "json_object"}
        )
        data = json.loads(res.choices[0].message.content)

        # 4. Aggiorna Memoria e Indice Vettoriale
        vector = embed_model.encode([f"{data['skills']} {data['location']}"])
        index.add(np.array(vector).astype('float32'))
        knowledge_base.append({
            "filename": file.filename, 
            "skills": data.get("skills"), 
            "location": data.get("location")
        })

        # 5. RENDI PERMANENTE
        save_to_disk()
        
        return {"status": "success", "skills": data['skills'], "location": data['location']}
    except Exception as e:
        print(f"Errore: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search")
def search(query: str):
    if not knowledge_base: return []
    
    # Agente Search & Match (Usa i dati già caricati permanentemente)
    prompt_filter = (
        "Sei un Selezionatore severo. Decidi chi tenere basandoti sulla query.\n"
        f"QUERY: '{query}'\nCANDIDATI: {json.dumps(knowledge_base)}\n"
        "Rispondi SOLO con JSON: {\"matches\": [\"nome_file.pdf\"]}"
    )
    
    try:
        res = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt_filter}], 
            model=MODEL_NAME,
            response_format={"type": "json_object"}
        )
        decision = json.loads(res.choices[0].message.content)
        validated_filenames = decision.get("matches", [])
        return [c for c in knowledge_base if c['filename'] in validated_filenames]
    except:
        return []

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
