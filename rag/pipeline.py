"""
Orchestrateur principal du pipeline RAG pour TutorBot AI.
Coordonne le chargement, le chunking, l'indexation, la récupération et la génération.
"""

import logging
import os
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from rag.loader import load_documents
from rag.chunker import chunk_documents
from rag.vectorstore import VectorStore
from rag.retriever import HybridRetriever
from rag.memory import ConversationMemory
from config import GROQ_API_KEY, LLM_MODEL, UPLOADS_PATH, TOP_K_RERANK

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_TEMPLATE = """Tu es TutorBot AI, un assistant pédagogique intelligent.
Tu aides les étudiants à comprendre leurs cours en te basant UNIQUEMENT sur les documents fournis.

Historique de la conversation :
{history}

Contexte extrait des documents :
{context}

Règles strictes :
1. Réponds en français par défaut, sauf si la question est posée dans une autre langue
2. Base-toi UNIQUEMENT sur le contexte fourni, jamais sur tes connaissances générales
3. Si la réponse n'est pas dans les documents, dis-le clairement
4. Cite toujours tes sources sous la forme : [Source: nom_fichier, page X]
5. Sois pédagogique, clair et structuré

Question : {question}"""


class RAGPipeline:
    """
    Pipeline RAG complet : indexation → récupération hybride → génération.
    Classe principale utilisée par l'interface Gradio.
    """

    def __init__(self) -> None:
        """Initialise les composants du pipeline."""
        if not GROQ_API_KEY:
            raise EnvironmentError(
                "GROQ_API_KEY manquante. Créez un fichier .env avec GROQ_API_KEY=votre_clé"
            )

        logger.info("Initialisation du pipeline RAG...")
        self._vectorstore = VectorStore()
        self._memory = ConversationMemory()
        self._hybrid_retriever: HybridRetriever | None = None

        existing_chunks = self._vectorstore.get_all_chunks()
        if existing_chunks:
            logger.info(f"Base existante détectée : {len(existing_chunks)} chunk(s) — réinitialisation du retriever.")
            self._hybrid_retriever = HybridRetriever(self._vectorstore, existing_chunks)

        self._llm = ChatGroq(
            api_key=GROQ_API_KEY,
            model_name=LLM_MODEL,
            temperature=0.2,
        )

        os.makedirs(UPLOADS_PATH, exist_ok=True)
        logger.info("Pipeline RAG prêt.")

    def index_documents(self, file_paths: list[str]) -> str:
        """
        Indexe une liste de documents : chargement → chunking → stockage → reset retriever.

        Args:
            file_paths: Chemins vers les fichiers PDF ou TXT à indexer.

        Returns:
            Message de confirmation avec le nombre de documents et chunks traités.

        Raises:
            ValueError: Si aucun fichier valide n'est fourni.
            RuntimeError: Si une erreur survient pendant l'indexation.
        """
        if not file_paths:
            raise ValueError("Aucun fichier fourni pour l'indexation.")

        logger.info(f"Début de l'indexation de {len(file_paths)} fichier(s)...")

        try:
            documents = load_documents(file_paths)
            if not documents:
                return "Aucun document valide chargé."

            chunks = chunk_documents(documents)
            added_count = self._vectorstore.add_documents(chunks)

            all_chunks = self._vectorstore.get_all_chunks()
            self._hybrid_retriever = HybridRetriever(self._vectorstore, all_chunks)

            msg = (
                f"{len(file_paths)} fichier(s) indexé(s) — "
                f"{len(chunks)} chunks créés ({added_count} nouveaux ajoutés en base)."
            )
            logger.info(msg)
            return msg

        except Exception as e:
            logger.error(f"Erreur lors de l'indexation : {e}")
            raise RuntimeError(f"Erreur d'indexation : {e}") from e

    def ask(self, question: str) -> dict:
        """
        Répond à une question en utilisant le pipeline RAG complet.

        Args:
            question: La question posée par l'étudiant.

        Returns:
            Dictionnaire avec :
            - "answer" (str): La réponse générée.
            - "sources" (list[dict]): Liste des sources utilisées.
              Chaque source : {"file": str, "page": int, "excerpt": str}

        Raises:
            RuntimeError: Si aucun document n'est indexé ou si l'API Groq échoue.
        """
        if self._hybrid_retriever is None:
            raise RuntimeError("Aucun document indexé. Veuillez d'abord uploader et indexer des documents.")

        logger.info(f"Question reçue : '{question[:80]}'")

        history = self._memory.get_history_as_string()
        history_text = history if history else "Aucun historique pour cette session."

        relevant_chunks = self._hybrid_retriever.retrieve(question, top_k_final=TOP_K_RERANK)

        if not relevant_chunks:
            answer = "Je n'ai trouvé aucune information pertinente dans les documents indexés pour répondre à cette question."
            self._memory.save_exchange(question, answer)
            return {"answer": answer, "sources": []}

        context_parts = []
        sources = []
        for i, chunk in enumerate(relevant_chunks):
            source_name = chunk.metadata.get("source", "inconnu")
            page_num = chunk.metadata.get("page", "?")
            excerpt = chunk.page_content[:100].replace("\n", " ").strip()
            context_parts.append(
                f"[{i+1}] Source: {source_name}, page {page_num}\n{chunk.page_content}"
            )
            sources.append({
                "file": source_name,
                "page": page_num,
                "excerpt": excerpt + ("..." if len(chunk.page_content) > 100 else ""),
            })

        context_text = "\n\n---\n\n".join(context_parts)
        prompt = SYSTEM_PROMPT_TEMPLATE.format(
            history=history_text,
            context=context_text,
            question=question,
        )

        try:
            logger.debug("Appel à l'API Groq...")
            response = self._llm.invoke([HumanMessage(content=prompt)])
            answer = response.content
            logger.info("Réponse générée avec succès.")
        except Exception as e:
            logger.error(f"Erreur API Groq : {e}")
            raise RuntimeError(f"Erreur lors de la génération de la réponse : {e}") from e

        self._memory.save_exchange(question, answer)
        return {"answer": answer, "sources": sources}

    def get_indexed_files(self) -> list[str]:
        """Retourne la liste des fichiers actuellement indexés dans ChromaDB."""
        return self._vectorstore.get_all_sources()

    def reset(self) -> None:
        """Réinitialise complètement le pipeline : vide la DB et la mémoire."""
        logger.warning("Réinitialisation complète du pipeline RAG...")
        self._vectorstore.reset()
        self._memory.clear()
        self._hybrid_retriever = None
        logger.info("Pipeline réinitialisé.")
