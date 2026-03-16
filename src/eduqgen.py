"""
EduQGen — Educational Question Generator
Compatible with LangChain v1.2+
"""

import os
import json
import re
from dataclasses import dataclass, field
from typing import List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from transformers import pipeline as hf_pipeline

BLOOMS_LEVELS = {
    "remember": {"level": 1, "description": "Recall facts and basic concepts", "verbs": ["define","list","recall","identify","name","state"]},
    "understand": {"level": 2, "description": "Explain ideas or concepts", "verbs": ["explain","summarize","describe","classify","interpret"]},
    "apply": {"level": 3, "description": "Use information in new situations", "verbs": ["use","solve","apply","demonstrate","implement"]},
    "analyze": {"level": 4, "description": "Draw connections among ideas", "verbs": ["analyze","differentiate","compare","contrast","examine"]},
}

@dataclass
class GeneratedQuestion:
    question: str
    blooms_level: str
    blooms_level_number: int
    source_context: str
    quality_score: float
    passed_filter: bool
    filter_reason: Optional[str] = None

@dataclass
class EduQGenConfig:
    chunk_size: int = 500
    chunk_overlap: int = 75
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k_retrieval: int = 3
    questions_per_level: int = 1
    min_question_length: int = 15
    max_question_length: int = 200
    min_quality_score: float = 0.4
    blooms_levels: List[str] = field(default_factory=lambda: ["remember","understand","apply","analyze"])

class DocumentIngester:
    def __init__(self, config: EduQGenConfig):
        self.config = config
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap,
            length_function=len, separators=["\n\n", "\n", ". ", " ", ""],
        )
    def load(self, file_path: str):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Document not found: {file_path}")
        ext = os.path.splitext(file_path)[1].lower()
        loader = PyPDFLoader(file_path) if ext == ".pdf" else TextLoader(file_path, encoding="utf-8")
        documents = loader.load()
        chunks = self.splitter.split_documents(documents)
        print(f"  Loaded: {os.path.basename(file_path)} -> {len(chunks)} chunks")
        return chunks

class VectorIndex:
    def __init__(self, config: EduQGenConfig):
        self.config = config
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.store = None
    def build(self, chunks):
        self.store = FAISS.from_documents(chunks, self.embeddings)
        print(f"  Vector index built: {len(chunks)} vectors")
        return self
    def retrieve(self, query: str, k: int = None) -> List[str]:
        k = k or self.config.top_k_retrieval
        docs = self.store.similarity_search(query, k=k)
        return [d.page_content for d in docs]

BLOOMS_PROMPTS = {
    "remember": PromptTemplate(input_variables=["context"], template="""Based on the course content below, write ONE recall question testing if a student can remember key facts. Use stems like: What is...? Define... List... Identify...\n\nCourse Content:\n{context}\n\nQuestion:"""),
    "understand": PromptTemplate(input_variables=["context"], template="""Based on the course content below, write ONE comprehension question testing if a student can explain core concepts. Use stems like: Explain how... Describe... Summarize...\n\nCourse Content:\n{context}\n\nQuestion:"""),
    "apply": PromptTemplate(input_variables=["context"], template="""Based on the course content below, write ONE application question asking the student to use the concepts practically. Use stems like: How would you use...? Give an example of... Apply...\n\nCourse Content:\n{context}\n\nQuestion:"""),
    "analyze": PromptTemplate(input_variables=["context"], template="""Based on the course content below, write ONE analysis question requiring the student to compare or break down concepts. Use stems like: Compare and contrast... What is the difference between... Analyze...\n\nCourse Content:\n{context}\n\nQuestion:"""),
}

class QuestionQualityFilter:
    def __init__(self, config: EduQGenConfig):
        self.config = config
    def score(self, question: str, blooms_level: str, context: str):
        score = 1.0
        penalties = []
        if len(question) < self.config.min_question_length:
            score -= 0.4; penalties.append(f"too short")
        if not question.strip().endswith("?"):
            score -= 0.3; penalties.append("no question mark")
        indicators = ["what","how","why","when","where","which","who","explain","describe","compare","define","list","analyze","apply","give"]
        if not any(i in question.lower() for i in indicators):
            score -= 0.3; penalties.append("no question word")
        context_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', context.lower()))
        question_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', question.lower()))
        if len(context_words & question_words) < 2:
            score -= 0.2; penalties.append("low context relevance")
        score = max(0.0, min(1.0, score))
        return score, ("; ".join(penalties) if penalties else "passed all checks")
    def filter(self, question: str, blooms_level: str, context: str) -> GeneratedQuestion:
        # Strip everything before the last "Question:" occurrence
        if "Question:" in question:
            question = question.split("Question:")[-1]
        # Strip everything before "Answer:" if present
        if "Answer:" in question:
            question = question.split("Answer:")[0]
        cleaned = question.strip()
        for prefix in ["Question:", "Q:", "Here is", "Here's"]:
            if cleaned.lower().startswith(prefix.lower()):
                cleaned = cleaned[len(prefix):].strip()
        score, reason = self.score(cleaned, blooms_level, context)
        passed = score >= self.config.min_quality_score
        return GeneratedQuestion(
            question=cleaned, blooms_level=blooms_level,
            blooms_level_number=BLOOMS_LEVELS[blooms_level]["level"],
            source_context=context[:200] + "..." if len(context) > 200 else context,
            quality_score=round(score, 3), passed_filter=passed,
            filter_reason=None if passed else reason,
        )

class QuestionGenerator:
    def __init__(self, config: EduQGenConfig, vector_index: VectorIndex, llm):
        self.config = config
        self.index = vector_index
        self.quality_filter = QuestionQualityFilter(config)
        self.chains = {level: BLOOMS_PROMPTS[level] | llm | StrOutputParser() for level in config.blooms_levels}
    def generate(self, topic: str) -> List[GeneratedQuestion]:
        all_questions = []
        for level in self.config.blooms_levels:
            query = f"{BLOOMS_LEVELS[level]['description']}: {topic}"
            context = "\n\n".join(self.index.retrieve(query))
            passed = []
            attempts = 0
            while len(passed) < self.config.questions_per_level and attempts < self.config.questions_per_level * 3:
                raw = self.chains[level].invoke({"context": context})
                gq = self.quality_filter.filter(raw, level, context)
                attempts += 1
                if gq.passed_filter:
                    passed.append(gq)
                else:
                    print(f"    [filter] Rejected ({level}): {gq.filter_reason}")
            all_questions.extend(passed)
        return all_questions

class EduQGen:
    def __init__(self, config: EduQGenConfig = None):
        self.config = config or EduQGenConfig()
        self.ingester = DocumentIngester(self.config)
        self.index = VectorIndex(self.config)
        self.generator = None
        self._questions: List[GeneratedQuestion] = []
        print("Initializing LLM (flan-t5-base)...")
        llm_pipeline = hf_pipeline("text-generation", model="distilgpt2", max_new_tokens=80, do_sample=True, temperature=0.5, repetition_penalty=1.3)
        self.llm = HuggingFacePipeline(pipeline=llm_pipeline)
        print("LLM ready.")
    def load_document(self, file_path: str):
        print(f"\n[1] Ingesting: {file_path}")
        chunks = self.ingester.load(file_path)
        print(f"\n[2] Building vector index...")
        self.index.build(chunks)
        self.generator = QuestionGenerator(self.config, self.index, self.llm)
        print("  Pipeline ready.")
        return self
    def generate(self, topic: str) -> List[GeneratedQuestion]:
        if not self.generator:
            raise RuntimeError("Call load_document() first.")
        print(f"\n[3] Generating questions for: '{topic}'")
        questions = self.generator.generate(topic)
        self._questions.extend(questions)
        passed = [q for q in questions if q.passed_filter]
        print(f"  Passed: {len(passed)}/{len(questions)}")
        return questions
    def display(self, questions: List[GeneratedQuestion] = None):
        qs = [q for q in (questions or self._questions) if q.passed_filter]
        print("\n" + "=" * 60)
        print(f"GENERATED QUESTIONS ({len(qs)} passed quality filter)")
        print("=" * 60)
        for q in qs:
            print(f"\n  [Level {q.blooms_level_number} — {q.blooms_level.capitalize()}]")
            print(f"  {BLOOMS_LEVELS[q.blooms_level]['description']}")
            print(f"  Score: {q.quality_score:.2f}")
            print(f"  Q: {q.question}")
    def export(self, output_path: str = "output/questions.json"):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        passed = [q for q in self._questions if q.passed_filter]
        with open(output_path, "w") as f:
            json.dump([{"question": q.question, "blooms_level": q.blooms_level, "blooms_level_number": q.blooms_level_number, "quality_score": q.quality_score, "source_context": q.source_context} for q in passed], f, indent=2)
        print(f"\n[4] Exported {len(passed)} questions to: {output_path}")

if __name__ == "__main__":
    os.makedirs("data/sample_docs", exist_ok=True)
    sample_path = "data/sample_docs/ml_intro.txt"
    if not os.path.exists(sample_path):
        with open(sample_path, "w") as f:
            f.write("""Introduction to Neural Networks

A neural network is a computational model inspired by biological neural networks in the brain.
It consists of layers of interconnected nodes called neurons. Each connection has a weight
that determines the strength of the signal passed between neurons.

Neural networks learn by adjusting weights through backpropagation. During training, the network
makes predictions, compares them to correct answers using a loss function, and adjusts weights
to minimize error. The optimizer such as Adam controls how weights are updated.

Activation functions like ReLU, sigmoid, and tanh introduce non-linearity, allowing networks
to learn complex patterns. Without non-linearity, a neural network behaves like linear regression.

Regularization techniques like dropout and batch normalization prevent overfitting by randomly
disabling neurons during training and normalizing activations respectively.""")

    print("=" * 60)
    print("EduQGen — Educational Question Generator")
    print("=" * 60)
    gen = EduQGen(config=EduQGenConfig(chunk_size=400, chunk_overlap=50, questions_per_level=1, min_quality_score=0.4))
    gen.load_document(sample_path)
    questions = gen.generate("neural networks and backpropagation")
    gen.display(questions)
    gen.export("output/questions.json")
    print("\nDone! See output/questions.json")