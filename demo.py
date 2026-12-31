"""Ask questions answered from text, image captions and table rows."""
from src.multimodal_rag import build_sample_rag

if __name__ == "__main__":
    rag = build_sample_rag()
    print("Indexed by modality:", rag.modality_counts())
    for question in [
        "Which solar panel gives 450 watts and what is its price?",
        "What does the roof installation photo show?",
        "How do I clean the panels and keep efficiency high?",
    ]:
        print("\nQ:", question)
        print(rag.answer(question)["answer"])
