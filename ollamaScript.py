import ollama
import json
import ast
import subprocess
from datasets import *
lcb_codegen = load_dataset("livecodebench/code_generation_lite", version_tag="release_v5", trust_remote_code = True, split = "test")
sortedDataset = lcb_codegen.sort("contest_date", reverse = True)
pickedDataset = sortedDataset.select(range(10))
print(pickedDataset)

client = ollama.Client()
model = "8bit"

def extractCode(chatOutput):
    chatLines = chatOutput.split('\n')
    chatLines = chatLines[1:-1]
    chatOutput = '\n'.join(chatLines)
    try:
        with open("generatedCode.py", "w") as script:
            script.write(chatOutput)
    except Exception as e:
        print(f"An error occurred: {e}")
    return chatOutput

def testCode(generatedCode, testCases):
    passedCount = 0
    for i, case in enumerate(testCases):
        rawInput = str(case["input"])
        expectedOutput = str(case["output"]).strip()
        try:
            result = subprocess.run(["python3", "generatedCode.py"],
                                    input = rawInput,
                                    text = True,
                                    capture_output= True)
            actualOutput = result.stdout.strip()
            if actualOutput == expectedOutput:
                passedCount += 1
            else:
                print(f"Test {i+1} failed. Expected: '{expectedOutput}', Got: '{actualOutput}' ")
        except Exception as e:
            print(f"Test {i+1} Execution Error: {e}")
    
    passed = passedCount == len(testCases)
    print(f"Result: {passedCount}/{len(testCases)} tests passed")
    return passed

for entry in pickedDataset: 
    prompt = f'{entry['question_title']}, {entry['question_content']}, use this starter code: {entry['starter_code']}, return the code in plain text without ``` or any other text beside code'
    response = client.generate(model = model, prompt = prompt)
    codeOutput = extractCode(response.response)
    testCases = json.loads(entry['public_test_cases'])
    passed = testCode(codeOutput, testCases)




