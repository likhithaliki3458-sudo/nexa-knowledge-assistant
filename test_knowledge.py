
from knowledge_base import KnowledgeEngine

engine = KnowledgeEngine()

while True:
    question = input("\nAsk a question (type exit to stop): ")

    if question.lower() == "exit":
        break

    result = engine.search(question)

    if result:
        print("\nTopic:", result["topic"])
        print("Answer:", result["answer"])
        print("Match score:", round(result["confidence"], 2))
    else:
        print("\nSorry, I couldn't find a relevant answer.")
