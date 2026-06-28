# 🌍 Agent RAG - Tourisme Maroc

Système **Agentic RAG (Retrieval-Augmented Generation)** permettant de répondre intelligemment aux questions liées au tourisme au Maroc en utilisant une base documentaire, une recherche vectorielle et un agent IA.

## 🚀 Fonctionnalités

* 📚 **Base documentaire** : Informations touristiques sur le Maroc
* 🔎 **Recherche vectorielle** : ChromaDB + HuggingFace Embeddings
* 🤖 **LLM** : Groq (`llama-3.1-8b-instant`) pour des réponses rapides
* 🧠 **Agent IA** : LangGraph avec mémoire, raisonnement et évaluation
* 💬 **Interface interactive** : Possibilité de poser des questions directement à l'agent

---

## 📦 Installation

### 1. Cloner le projet

```bash
git clone https://github.com/votre-username/rag-agentic-maroc.git

cd rag-agentic-maroc
```

### 2. Créer un environnement virtuel

```bash
python3 -m venv venv

source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Configurer la clé API Groq

Créer un fichier `.env` :

```env
GROQ_API_KEY=votre_cle_api
```

### 5. Initialiser la base vectorielle

```bash
python3 -c "from src.main import setup_database; setup_database()"
```

---

## 🎯 Utilisation

### Mode interactif

Lancer l'agent et poser des questions :

```bash
python3 mode_interactif.py
```

### Tester l'agent avec des questions prédéfinies

```bash
python3 src/main.py
```

---

## 📊 Structure du projet

```
rag-agentic-project/

├── src/
│   ├── agents/
│   │   └── rag_agent.py
│   │
│   ├── tools/
│   │   └── search_tools.py
│   │
│   ├── config.py
│   ├── main.py
│   ├── document_processor.py
│   └── vector_store.py
│
├── docs/
│   └── tourism_info.txt
│
├── tests/
│   └── test_agent.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🛠️ Technologies utilisées

* **LangChain** : Framework pour construire les applications IA
* **LangGraph** : Gestion et orchestration des agents
* **Groq** : Modèle LLM rapide (`llama-3.1-8b-instant`)
* **ChromaDB** : Base de données vectorielle
* **HuggingFace** : Modèles d'embeddings
* **Python** : Langage principal du projet

---

## 📌 Architecture du système

```
Question utilisateur
        |
        v
Agent RAG LangGraph
        |
        +----------------+
        |                |
        v                v
Recherche        Génération réponse
Vectorielle      avec LLM Groq
        |
        v
Base documentaire Maroc
```

---

## 📄 Licence

Projet académique réalisé dans le cadre d'un projet de Master.

