import os
from dotenv import load_dotenv

# Charger le fichier .env
load_dotenv()

# Vérifier la clé
api_key = os.getenv("GROQ_API_KEY")
print(f"Clé API trouvée: {api_key is not None}")
if api_key:
    print(f"Clé: {api_key[:15]}...")
else:
    print("❌ Clé API non trouvée!")
    
# Tester Groq
try:
    from langchain_groq import ChatGroq
    
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.7,
        api_key=api_key
    )
    
    response = llm.invoke(["Dis bonjour en français"])
    print("✅ Connexion Groq réussie!")
    print(f"Réponse: {response.content}")
except Exception as e:
    print(f"❌ Erreur: {e}")
