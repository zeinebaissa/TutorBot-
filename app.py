"""
TutorBot AI — Interface Gradio 5/6.x
Point d'entrée de l'application.
"""

import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr
from rag.pipeline import RAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

pipeline: RAGPipeline | None = None


def init_pipeline() -> str:
    """Initialise le pipeline RAG au démarrage."""
    global pipeline
    try:
        pipeline = RAGPipeline()
        files = pipeline.get_indexed_files()
        if files:
            return f"Pipeline prêt — {len(files)} fichier(s) déjà indexé(s)."
        return "Pipeline prêt. Uploadez vos documents pour commencer."
    except EnvironmentError as e:
        return f"Erreur de configuration : {e}"
    except Exception as e:
        logger.error(f"Erreur d'initialisation : {e}")
        return f"Erreur lors de l'initialisation : {e}"


def index_documents(files) -> tuple[str, str]:
    """Indexe les fichiers uploadés."""
    global pipeline
    if pipeline is None:
        return "Pipeline non initialisé.", ""
    if not files:
        return "Aucun fichier sélectionné.", _get_indexed_files_text()
    file_paths = [f.name for f in files]
    try:
        msg = pipeline.index_documents(file_paths)
        return f"Indexation réussie : {msg}", _get_indexed_files_text()
    except Exception as e:
        logger.error(f"Erreur indexation : {e}")
        return f"Erreur : {e}", _get_indexed_files_text()


def chat(question: str, history: list) -> tuple[list, str, str]:
    """
    Traite une question et retourne l'historique mis à jour.
    history est une liste de dicts {"role": ..., "content": ...} (format Gradio 5+).
    """
    global pipeline
    if not question.strip():
        return history, "", ""

    if pipeline is None:
        history = history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": "Pipeline non initialisé. Veuillez recharger la page."},
        ]
        return history, "", ""

    if not pipeline.get_indexed_files():
        history = history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": "Aucun document indexé. Uploadez et indexez d'abord vos documents de cours."},
        ]
        return history, "", ""

    try:
        result = pipeline.ask(question)
        history = history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": result["answer"]},
        ]
        return history, "", _format_sources_markdown(result["sources"])
    except RuntimeError as e:
        history = history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": f"Erreur : {e}"},
        ]
        return history, "", ""
    except Exception as e:
        logger.error(f"Erreur inattendue : {e}")
        history = history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": "Une erreur inattendue s'est produite. Vérifiez les logs."},
        ]
        return history, "", ""


def reset_pipeline() -> tuple[list, str, str, str]:
    """Réinitialise le pipeline, le chat et la mémoire."""
    global pipeline
    if pipeline is None:
        return [], "Pipeline non initialisé.", "", ""
    try:
        pipeline.reset()
        return [], "Base de données et mémoire réinitialisées.", "Aucun fichier indexé.", ""
    except Exception as e:
        return [], f"Erreur : {e}", _get_indexed_files_text(), ""


def _get_indexed_files_text() -> str:
    """Retourne la liste des fichiers indexés sous forme de texte."""
    global pipeline
    if pipeline is None:
        return ""
    files = pipeline.get_indexed_files()
    if not files:
        return "Aucun fichier indexé."
    return "\n".join(f"• {f}" for f in files)


def _format_sources_markdown(sources: list[dict]) -> str:
    """Formate les sources en Markdown pour l'accordéon."""
    if not sources:
        return "_Aucune source disponible._"
    lines = ["### Sources utilisées\n"]
    for i, src in enumerate(sources, 1):
        file_name = src.get("file", "inconnu")
        page = src.get("page", "?")
        excerpt = src.get("excerpt", "")
        lines.append(f"**[{i}] {file_name}** — page {page}")
        if excerpt:
            lines.append(f"> _{excerpt}_")
        lines.append("")
    return "\n".join(lines)


# --- Initialisation ---
init_message = init_pipeline()
logger.info(init_message)

# --- Interface Gradio ---
with gr.Blocks(title="TutorBot AI") as demo:

    gr.Markdown("# TutorBot AI — Assistant Pédagogique Intelligent", elem_classes="header")
    gr.Markdown(
        "Posez vos questions sur vos cours • Toutes universités, toutes filières",
        elem_classes="header",
    )

    with gr.Row():
        # Colonne gauche — documents (30%)
        with gr.Column(scale=3):
            gr.Markdown("### Documents de cours")

            file_upload = gr.File(
                label="Uploader vos documents",
                file_types=[".pdf", ".txt"],
                file_count="multiple",
            )
            index_btn = gr.Button("Indexer les documents", variant="primary")
            index_status = gr.Textbox(
                label="Statut",
                value=init_message,
                interactive=False,
                lines=2,
            )
            indexed_files_box = gr.Textbox(
                label="Fichiers indexés",
                value=_get_indexed_files_text() or "Aucun fichier indexé.",
                interactive=False,
                lines=5,
            )
            reset_btn = gr.Button("Réinitialiser la base", variant="stop")

        # Colonne droite — chat (70%)
        with gr.Column(scale=7):
            gr.Markdown("### Posez vos questions")

            chatbot = gr.Chatbot(
                label="TutorBot AI",
                height=450,
                show_label=True,
            )

            question_box = gr.Textbox(
                label="Votre question",
                placeholder="Ex : Qu'est-ce qu'un algorithme de tri ? Explique le théorème de Pythagore.",
                lines=2,
            )

            with gr.Row():
                send_btn = gr.Button("Envoyer", variant="primary", scale=4)
                clear_btn = gr.Button("Effacer le chat", scale=1)

            gr.Examples(
                examples=[
                    "Résume le chapitre 1",
                    "Quels sont les points clés ?",
                    "Explique ce concept en détail",
                    "Donne-moi un exemple pratique",
                    "Quelles sont les définitions importantes ?",
                ],
                inputs=question_box,
                label="Questions suggérées",
            )

            with gr.Accordion("Sources utilisées (dernière réponse)", open=False):
                sources_display = gr.Markdown("_Posez une question pour voir les sources._")

    # --- Événements ---
    index_btn.click(
        fn=index_documents,
        inputs=[file_upload],
        outputs=[index_status, indexed_files_box],
    )

    send_btn.click(
        fn=chat,
        inputs=[question_box, chatbot],
        outputs=[chatbot, question_box, sources_display],
    )

    question_box.submit(
        fn=chat,
        inputs=[question_box, chatbot],
        outputs=[chatbot, question_box, sources_display],
    )

    clear_btn.click(
        fn=lambda: ([], ""),
        outputs=[chatbot, sources_display],
    )

    reset_btn.click(
        fn=reset_pipeline,
        outputs=[chatbot, index_status, indexed_files_box, sources_display],
    )


if __name__ == "__main__":
    logger.info("Démarrage de TutorBot AI sur http://localhost:7860")
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(primary_hue="indigo"),
        css=".header { text-align: center; margin-bottom: 0.5em; }",
    )
