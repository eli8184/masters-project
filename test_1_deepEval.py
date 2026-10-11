from deepeval.metrics import AnswerRelevancyMetric, GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.models import OllamaModel
from deepeval import assert_test
import pytest

def test_correctness():
    local_llama = OllamaModel(
        model="8bit",
        base_url="http://localhost:11434",
        temperature=0.0
    )

    test_case = LLMTestCase(
        input="What is the capital of France?",
        expected_output = "Paris",
        actual_output="The capital of France is Paris."
    )

    metric = GEval(
        name="correctness",
        model=local_llama, 
        criteria="Check if the actual output is the same as the expected output. Don't focus on the formatting, as long as the answer is the same and gives a true answer.", 
        evaluation_params = [LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
        threshold=0.5
    )

    metric.measure(test_case)
    print(metric.score)
    print(metric.reason)
    assert_test(test_case, [metric])