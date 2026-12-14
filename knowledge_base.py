
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KNOWLEDGE_BASE = [
    {
        "topic": "Artificial Intelligence",
        "question": "What is artificial intelligence?",
        "keywords": "AI intelligent machines reasoning problem solving automation",
        "answer": """Artificial Intelligence (AI) is a branch of computer science
that develops computer systems capable of performing tasks that normally
require human intelligence.

Its capabilities include learning, reasoning, problem solving,
language understanding and decision making.

Applications include virtual assistants, healthcare systems,
recommendation engines and autonomous vehicles."""
    },
    {
        "topic": "Machine Learning",
        "question": "What is machine learning?",
        "keywords": "ML training data prediction patterns algorithms",
        "answer": """Machine Learning (ML) is a subset of Artificial Intelligence
that allows computers to learn patterns from data and make predictions
without being explicitly programmed for every situation.

Its major types are supervised learning, unsupervised learning
and reinforcement learning."""
    },
    {
        "topic": "Natural Language Processing",
        "question": "What is natural language processing?",
        "keywords": "NLP human language text speech computers linguistics",
        "answer": """Natural Language Processing (NLP) is a field of AI that
enables computers to process, understand and interpret human language.

Common applications include chatbots, language translation,
sentiment analysis, speech recognition and text summarization."""
    },
    {
        "topic": "Deep Learning",
        "question": "What is deep learning?",
        "keywords": "neural networks layers training artificial brain",
        "answer": """Deep Learning is a subset of Machine Learning that uses
artificial neural networks with multiple layers to identify complex
patterns in large datasets.

It is commonly used in image recognition, speech processing
and advanced language models."""
    },
    {
        "topic": "Chatbots",
        "question": "What is a chatbot?",
        "keywords": "conversational agent virtual assistant questions answers",
        "answer": """A chatbot is a software application designed to communicate
with users through text or voice.

Chatbots can answer questions, provide information and automate
customer support. They may use predefined rules, information retrieval
or generative AI models."""
    },
    {
        "topic": "Supervised Learning",
        "question": "What is supervised learning?",
        "keywords": "labelled data input output classification regression",
        "answer": """Supervised Learning is a machine learning technique in which
a model is trained using labelled examples.

The model learns the relationship between inputs and their known outputs.
Common tasks include classification and regression."""
    },
    {
        "topic": "Unsupervised Learning",
        "question": "What is unsupervised learning?",
        "keywords": "unlabelled data clustering grouping patterns",
        "answer": """Unsupervised Learning is a machine learning approach that
finds patterns and structures in data without labelled answers.

Common techniques include clustering and dimensionality reduction."""
    },
    {
        "topic": "Reinforcement Learning",
        "question": "What is reinforcement learning?",
        "keywords": "agent environment reward penalty actions policy",
        "answer": """Reinforcement Learning is a machine learning method in which
an agent learns by interacting with an environment.

It receives rewards or penalties for its actions and learns a strategy
that aims to maximize its total reward."""
    },
    {
        "topic": "Neural Networks",
        "question": "What is a neural network?",
        "keywords": "neurons nodes weights layers connections brain",
        "answer": """A neural network is a computational model inspired by the
human brain. It contains interconnected artificial neurons arranged
in layers.

The network learns patterns by adjusting connection weights during training."""
    },
    {
        "topic": "Tokenization",
        "question": "What is tokenization in NLP?",
        "keywords": "tokens words sentences text splitting preprocessing",
        "answer": """Tokenization is an NLP preprocessing technique that divides
text into smaller units called tokens.

Tokens may be individual words, subwords or sentences.
It is commonly used before text classification and language analysis."""
    },
    {
        "topic": "Sentiment Analysis",
        "question": "What is sentiment analysis?",
        "keywords": "opinion emotion positive negative neutral classification",
        "answer": """Sentiment Analysis is an NLP technique used to identify
opinions and emotions expressed in text.

It commonly classifies text as positive, negative or neutral.
It is used in customer feedback analysis and social media monitoring."""
    },
    {
        "topic": "Text Summarization",
        "question": "What is text summarization?",
        "keywords": "shorten document important information extractive abstractive",
        "answer": """Text Summarization is the process of creating a shorter
version of a document while preserving its important information.

Extractive summarization selects important sentences from the original
text, while abstractive summarization generates new wording."""
    },
    {
        "topic": "TF-IDF",
        "question": "What is TF-IDF?",
        "keywords": "term frequency inverse document frequency text weighting",
        "answer": """TF-IDF stands for Term Frequency-Inverse Document Frequency.

It is a numerical technique used to estimate the importance of a word
in a document relative to a collection of documents.

It gives higher importance to terms that are frequent in a particular
document but less common across the collection."""
    },
    {
        "topic": "Cosine Similarity",
        "question": "What is cosine similarity?",
        "keywords": "vector angle similarity text comparison mathematical",
        "answer": """Cosine Similarity measures the similarity between two
vectors by calculating the cosine of the angle between them.

In NLP, it is commonly used to compare a user's question with
stored text representations."""
    },
    {
        "topic": "Information Retrieval",
        "question": "What is information retrieval?",
        "keywords": "search documents relevant information query ranking",
        "answer": """Information Retrieval is the process of finding relevant
information from a collection of documents based on a user's query.

Search engines and document question answering systems use
information retrieval techniques."""
    },
    {
        "topic": "Python",
        "question": "What is Python?",
        "keywords": "programming language interpreted high level software",
        "answer": """Python is a high-level, interpreted programming language
known for its readable syntax.

It is widely used in artificial intelligence, machine learning,
data science, automation and web development."""
    },
    {
        "topic": "Algorithms",
        "question": "What is an algorithm?",
        "keywords": "steps instructions problem solving computation",
        "answer": """An algorithm is a finite sequence of well-defined steps
designed to solve a problem or complete a task.

Algorithms are fundamental to programming and computer science."""
    },
    {
        "topic": "Datasets",
        "question": "What is a dataset?",
        "keywords": "data collection records training testing machine learning",
        "answer": """A dataset is an organized collection of related data.

Datasets are used to train, validate and test machine learning models.
They may contain text, numbers, images or other information."""
    },
    {
        "topic": "Speech Recognition",
        "question": "What is speech recognition?",
        "keywords": "voice audio spoken language transcription",
        "answer": """Speech Recognition is a technology that converts spoken
language into text.

It is used in voice assistants, transcription software
and voice-controlled applications."""
    },
    {
        "topic": "Applications of AI",
        "question": "What are the applications of artificial intelligence?",
        "keywords": "healthcare education finance transport robotics business",
        "answer": """Artificial Intelligence is used in many industries.

Examples include medical image analysis in healthcare,
personalized learning in education, fraud detection in banking,
navigation in transportation and automation in manufacturing."""
    }
]



class KnowledgeEngine:

    def __init__(self):
        self.searchable_text = [
            (
                item["topic"] + " " +
                item["question"] + " " +
                item["keywords"] + " " +
                item["answer"]
            )
            for item in KNOWLEDGE_BASE
        ]

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        self.vectors = self.vectorizer.fit_transform(
            self.searchable_text
        )

    def search(self, user_question):

        query_vector = self.vectorizer.transform([user_question])

        similarities = cosine_similarity(
            query_vector,
            self.vectors
        ).flatten()

        best_index = similarities.argmax()
        confidence = float(similarities[best_index])

        if confidence < 0.05:
            return None

        result = KNOWLEDGE_BASE[best_index].copy()
        result["confidence"] = confidence

        return result

