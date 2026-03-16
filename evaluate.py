"""
EduQGen — Evaluation Framework
================================
Evaluates generated questions on:
  1. Bloom's taxonomy alignment accuracy
  2. Question diversity (no duplicates)
  3. Context relevance score
  4. Aggregate quality metrics

Used to satisfy the "Development and execution of test cases" 
and "Data analysis of results" requirements from the NSERC USRA project.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import List, Dict

from src.eduqgen import GeneratedQuestion, BLOOMS_LEVELS


# ─────────────────────────────────────────────────────────
# TEST CASES
# ─────────────────────────────────────────────────────────

@dataclass
class TestCase:
    name: str
    question: str
    expected_level: str
    context: str


TEST_CASES = [
    # --- SHOULD PASS ---
    TestCase(
        name="valid_remember",
        question="What is backpropagation?",
        expected_level="remember",
        context="Backpropagation is a method used to train neural networks by adjusting weights.",
    ),
    TestCase(
        name="valid_understand",
        question="Explain how dropout prevents overfitting in neural networks.",
        expected_level="understand",
        context="Dropout is a regularization technique that randomly disables neurons during training to prevent overfitting.",
    ),
    TestCase(
        name="valid_apply",
        question="How would you apply gradient descent to minimize a loss function in a classification task?",
        expected_level="apply",
        context="Gradient descent is an optimization algorithm that adjusts weights by moving in the direction of steepest descent of the loss function.",
    ),
    TestCase(
        name="valid_analyze",
        question="Compare and contrast ReLU and sigmoid activation functions in terms of their effect on gradient flow.",
        expected_level="analyze",
        context="ReLU and sigmoid are activation functions. ReLU avoids the vanishing gradient problem. Sigmoid saturates at extreme values, causing vanishing gradients.",
    ),

    # --- SHOULD FAIL FILTER ---
    TestCase(
        name="too_short",
        question="What?",
        expected_level="remember",
        context="Neural networks learn through backpropagation.",
    ),
    TestCase(
        name="no_question_mark",
        question="Explain how neural networks work",
        expected_level="understand",
        context="Neural networks process information through layers of neurons.",
    ),
    TestCase(
        name="meta_commentary",
        question="Here is a question based on the context: What is a neural network?",
        expected_level="remember",
        context="A neural network is a computational model inspired by the brain.",
    ),
    TestCase(
        name="no_context_relevance",
        question="What is the capital of France?",
        expected_level="remember",
        context="Backpropagation updates weights using the chain rule of calculus.",
    ),
]


# ─────────────────────────────────────────────────────────
# EVALUATOR
# ─────────────────────────────────────────────────────────

class EduQGenEvaluator:
    """Runs test cases and computes aggregate evaluation metrics."""

    def __init__(self, min_quality_score: float = 0.5):
        from src.eduqgen import QuestionQualityFilter, EduQGenConfig
        config = EduQGenConfig(min_quality_score=min_quality_score)
        self.filter = QuestionQualityFilter(config)
        self.results: List[Dict] = []

    def run_test_cases(self) -> Dict:
        """Run all predefined test cases and report results."""
        print("=" * 60)
        print("RUNNING TEST CASES")
        print("=" * 60)

        passed_tests = 0
        failed_tests = 0

        for tc in TEST_CASES:
            gq = self.filter.filter(tc.question, tc.expected_level, tc.context)
            expected_pass = tc.name.startswith("valid_")
            actual_pass = gq.passed_filter
            test_passed = expected_pass == actual_pass

            status = "✔ PASS" if test_passed else "✘ FAIL"
            if test_passed:
                passed_tests += 1
            else:
                failed_tests += 1

            print(f"\n  [{status}] {tc.name}")
            print(f"    Question:       '{tc.question[:70]}'")
            print(f"    Expected filter: {'PASS' if expected_pass else 'FAIL'}")
            print(f"    Actual filter:   {'PASS' if actual_pass else 'FAIL'}")
            print(f"    Quality score:   {gq.quality_score:.3f}")
            if not actual_pass:
                print(f"    Reason:          {gq.filter_reason}")

        total = len(TEST_CASES)
        accuracy = passed_tests / total
        print(f"\n  Test Results: {passed_tests}/{total} passed ({accuracy:.1%} accuracy)")
        return {"passed": passed_tests, "failed": failed_tests, "accuracy": accuracy}

    def evaluate_questions(self, questions: List[GeneratedQuestion]) -> Dict:
        """
        Compute aggregate metrics for a set of generated questions.
        """
        passed = [q for q in questions if q.passed_filter]

        if not passed:
            return {"error": "No questions passed the quality filter."}

        # 1. Quality score distribution
        scores = [q.quality_score for q in passed]
        avg_score = sum(scores) / len(scores)
        min_score = min(scores)
        max_score = max(scores)

        # 2. Bloom's level coverage
        level_counts = Counter(q.blooms_level for q in passed)
        level_coverage = len(level_counts) / len(BLOOMS_LEVELS)

        # 3. Question length analysis
        lengths = [len(q.question) for q in passed]
        avg_length = sum(lengths) / len(lengths)

        # 4. Diversity: rough lexical deduplication
        question_sets = [set(re.findall(r'\b\w+\b', q.question.lower())) for q in passed]
        duplicates = 0
        for i in range(len(question_sets)):
            for j in range(i + 1, len(question_sets)):
                jaccard = len(question_sets[i] & question_sets[j]) / len(question_sets[i] | question_sets[j])
                if jaccard > 0.7:
                    duplicates += 1
        diversity_score = 1.0 - (duplicates / max(1, len(passed) * (len(passed) - 1) / 2))

        metrics = {
            "total_generated": len(questions),
            "total_passed": len(passed),
            "pass_rate": len(passed) / len(questions),
            "quality_scores": {
                "mean": round(avg_score, 3),
                "min": round(min_score, 3),
                "max": round(max_score, 3),
            },
            "blooms_coverage": {
                "levels_covered": list(level_counts.keys()),
                "coverage_ratio": round(level_coverage, 3),
                "distribution": dict(level_counts),
            },
            "avg_question_length": round(avg_length, 1),
            "diversity_score": round(diversity_score, 3),
        }

        return metrics

    def print_report(self, metrics: Dict):
        """Print a formatted evaluation report."""
        print("\n" + "=" * 60)
        print("EVALUATION REPORT")
        print("=" * 60)
        print(f"\nGeneration Statistics:")
        print(f"  Total generated:   {metrics['total_generated']}")
        print(f"  Passed filter:     {metrics['total_passed']}")
        print(f"  Pass rate:         {metrics['pass_rate']:.1%}")

        qs = metrics['quality_scores']
        print(f"\nQuality Scores:")
        print(f"  Mean:  {qs['mean']}")
        print(f"  Min:   {qs['min']}")
        print(f"  Max:   {qs['max']}")

        bc = metrics['blooms_coverage']
        print(f"\nBloom's Taxonomy Coverage:")
        print(f"  Levels covered:    {bc['levels_covered']}")
        print(f"  Coverage ratio:    {bc['coverage_ratio']:.1%}")
        print(f"  Distribution:      {bc['distribution']}")

        print(f"\nOther Metrics:")
        print(f"  Avg question length: {metrics['avg_question_length']} chars")
        print(f"  Diversity score:     {metrics['diversity_score']:.3f} (1.0 = fully unique)")


# ─────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    evaluator = EduQGenEvaluator(min_quality_score=0.5)

    # Run predefined test cases
    test_results = evaluator.run_test_cases()

    # If questions have been generated, load and evaluate them
    try:
        with open("output/questions.json") as f:
            raw = json.load(f)

        from src.eduqgen import GeneratedQuestion
        questions = [
            GeneratedQuestion(
                question=q["question"],
                blooms_level=q["blooms_level"],
                blooms_level_number=q["blooms_level_number"],
                source_context=q["source_context"],
                quality_score=q["quality_score"],
                passed_filter=True,
            )
            for q in raw
        ]

        metrics = evaluator.evaluate_questions(questions)
        evaluator.print_report(metrics)

        # Save metrics
        import os
        os.makedirs("output", exist_ok=True)
        with open("output/evaluation_report.json", "w") as f:
            json.dump({**test_results, **metrics}, f, indent=2)
        print("\nEvaluation report saved to: output/evaluation_report.json")

    except FileNotFoundError:
        print("\nNo questions.json found. Run src/eduqgen.py first to generate questions.")
