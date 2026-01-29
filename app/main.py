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

# Motore Semantico
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
index = faiss.IndexFlatL2(384)
knowledge_base = [] 

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL_NAME = "llama-3.1-8b-instant"

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
def upload(file: UploadFile = File(...)):
    try:
        text_content = ""
        with pdfplumber.open(file.file) as pdf:
            for page in pdf.pages:
                text_content += (page.extract_text() or "") + "\n"

        # Agente Parser: estrazione pulita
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

        skills = data.get("skills", "N/A")
        location = data.get("location", "N/A")

        # Salvataggio
        vector = embed_model.encode([f"{skills} {location}"])
        index.add(np.array(vector).astype('float32'))
        knowledge_base.append({"filename": file.filename, "skills": skills, "location": location})
        
        print(f"--- [OK] Caricato: {file.filename} ({location})")
        return {"status": "success", "skills": skills, "location": location}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search")
def search(query: str):
    if not knowledge_base: return []
    
    # 1. Recupero tutti i candidati
    print(f"--- [SEARCH] Query: {query}")
    
    # 2. AGENTE SEARCH & MATCH (Filtro Drastico)
    # Mandiamo all'AI la lista completa e chiediamo di decidere chi tenere
    prompt_filter = (
        "Sei un Selezionatore严厉 (severo). Ti darò una query di ricerca e una lista di candidati.\n"
        f"QUERY DELL'UTENTE: '{query}'\n\n"
        f"CANDIDATI DISPONIBILI: {json.dumps(knowledge_base)}\n\n"
        "ISTRUZIONI:\n"
        "1. Se l'utente specifica una città (es. Singapore), SCARTA chiunque non sia in quella città.\n"
        "2. Se l'utente specifica una skill (es. AI), SCARTA chi non ha attinenza.\n"
        "3. Se la query è 'A o B', tieni solo i match di A e i match di B.\n"
        "4. Sii estremamente selettivo. Meglio zero risultati che risultati sbagliati.\n\n"
        "Rispondi SOLO con un oggetto JSON contenente l'array dei nomi dei file scelti.\n"
        "Esempio: {\"matches\": [\"file1.pdf\"]}"
    )
    
    try:
        res = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt_filter}], 
            model=MODEL_NAME,
            response_format={"type": "json_object"}
        )
        decision = json.loads(res.choices[0].message.content)
        validated_filenames = decision.get("matches", [])
        
        print(f"--- [AI DECISION] Ha deciso di tenere: {validated_filenames}")

        # Filtriamo la knowledge base
        final_results = [c for c in knowledge_base if c['filename'] in validated_filenames]
        return final_results
    except Exception as e:
        print(f"--- [ERRORE FILTRO] {e}")
        return [] # Se c'è un errore, non mostriamo nulla invece di mostrare tutto

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
