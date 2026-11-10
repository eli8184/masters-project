# Code complexity, tokens and structure across quantizations

Follow-up to the proof-of-concept feedback: (1) the time complexity of the generated code compared with
the optimal solution, and (2) tokens, vocabulary diversity and code structures (nested loops,
recursion...), to explain why the Q4_K_M coding answers took longer to execute.

Nothing was regenerated: every number comes from the code the models already wrote in the benchmark runs
(`raw_response` in `results/codegen_*.csv`). It was parsed (`codeStructure.py`) and re-executed with
timing (`complexityBench.py`, CPU only), then summarized (`complexityAnalysis.py`).

## How to reproduce

```
python codeStructure.py                      # static analysis, no code executed
python complexityBench.py --dataset <LiveCodeBench release_v5 jsonl> --set main
python complexityBench.py --dataset <...> --set hard
python complexityAnalysis.py                 # tables, summary and figures
```

Check: the re-executed tests reproduce the original pass counts on 299 of 300 solutions (main + hard,
all quantizations). The only differences are 7 cases right at the 6 s limit.

## Findings (main set, 75 problems, greedy run unless noted)

**1. The extra execution time of Q4_K_M is timeouts, and they come from a few solutions.**
Q4_K_M: 87 test cases over the 6 s limit, from 6 solutions. Q8_0: 10 timeouts (1 solution). FP16: 1
timeout (1 solution). Total running time over all tests: 8.9 min vs 1.6 min vs 0.4 min
(`figures/execution_time_by_quant.png`). On the problems where a quantization wrote exactly the same code as
FP16, running time is the same (geometric-mean ratio 0.96 to 0.99), which confirms the measurements are
not noise.

**2. Reading the code shows two different causes** (`complexity_summary.txt`):
- 48 of the 87 Q4 timeouts come from two loops that never terminate (3292, 3484). That is a logic bug,
  not a complexity issue: 3484 times out even at n <= 100.
- 39 come from four solutions with a worse complexity class than the optimal algorithm. The worst
  builds a 10^5 x 10^5 table (`figures/loglog_3647.png`); the others are O(n^2) solutions to problems with
  O(n) or O(n log n) answers.

**3. Against the optimal complexity.** Only 16 of the 75 problems have limits large enough for complexity
to decide the result. On the other 59, n <= 100 and any correct algorithm runs in microseconds
(`benchmark/codegen_optimal_complexity.json`, labeled by hand from the constraints). On those 16
problems, Q4_K_M wrote a slower-than-optimal solution on 4, FP16 and Q8_0 on 1 each. Paired sign test,
Q4 vs FP16: p = 0.375. The direction is consistent, but one greedy run is not enough to call it
significant.

**4. Measured growth rate (log-log slope).** Where it can be fitted, the exponent is about 1.0 for all three
quantizations (linear, matching the optimum). Only 7% of completed test cases run for 1 ms or longer, so
it can be fitted for only 2 to 4 solutions per quantization. Most test inputs are too small for growth to
show.

**5. Structure does not change with quantization** (2,250 solutions from the 10 sampled runs,
`figures/code_structures_by_quant.png`). Nested loops 28 / 28 / 26 %, sorting 11 / 11 / 10 %, hash maps
20 / 20 / 18 %, recursion 4 / 4 / 3 % (FP16 / Q8_0 / Q4_K_M). A random-forest classifier trained to
tell the quantization from 18 structural features (held-out problems) reaches 34.1% accuracy against
33.3% chance (95th percentile 35.8%). From structure alone, the quantizations cannot be told apart.

**6. Q4 rewrites the code more often, but not differently in kind.** The text is identical to FP16 on
61% of problems for Q8_0 and 16% for Q4_K_M, and the AST shape is identical on 64% and 19%.

**7. Tokens and vocabulary.** Median output tokens: 100 / 98 / 97. Q4's higher mean in the greedy run
(171 vs 132) comes from one answer cut off at the 4096-token cap. In the sampled runs Q4's answers are
the shortest on average (129 vs 144 tokens). Vocabulary diversity (MATTR over code tokens) is 0.51 for
all three. None of the 2,550 responses contain explanation text around the code.

**8. Accuracy by structure.** Solutions with nested loops solve fewer problems (17–19% vs 27–28%), and
recursive ones solve none, at every quantization. The structure goes with problem difficulty, not with
the quantization.

**Hard set (25 problems).** All three quantizations time out often (113 / 84 / 107 cases). No difference
in running time vs FP16 (paired p > 0.5).

## Caveats

- The optimal-complexity labels are written by hand from each problem's constraints; review before citing.
- Timings were measured on a laptop. Absolute times differ from Hawk; the comparison between quantizations
  does not, since all three ran on the same machine.
- The static complexity estimate assumes every loop runs over the input, so it is an upper bound on
  structure. The measured timings and timeouts are the evidence for the complexity findings.
- Executing the sampled runs' code (10 seeds x 3 quantizations) would give enough problems for a
  significance test on finding 3.
