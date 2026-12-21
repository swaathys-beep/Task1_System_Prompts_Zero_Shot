# Task 1 – System Prompts and Zero-Shot Prompting

## Objective
To understand how system prompts influence the performance of a Large Language Model (LLM) in customer-support ticket classification.

## 1. System Prompt Design

Created three versions of a system prompt to compare their performance.

- **V1 – Complete Prompt:** Includes Role, Task, Tone, Constraints, and Output Format.
- **V2 – Without Output Format:** Removes only the output format section from V1.
- **V3 – Without Constraints:** Removes the constraints section from V2.

The model used was `Qwen/Qwen2.5-0.5B-Instruct`, running locally on CPU.

## 2. Dataset

Created 10 customer-support tickets covering four categories:

- Account
- Billing
- Technical
- General

Each ticket was assigned a correct category and priority (High, Medium, or Low) for evaluation.

## 3. Zero-Shot Experiment

Tested all three prompt versions on the same 10 tickets without providing examples in the prompt.

### Results

| Metric | V1 | V2 | V3 |
|---|---:|---:|---:|
| Overall Accuracy | 20% | 0% | 0% |
| Category Accuracy | 40% | 30% | 30% |
| Priority Accuracy | 30% | 30% | 30% |
| Inference Time | 182.67 sec | 163.01 sec | 86.14 sec |

Overall accuracy measures tickets for which both category and priority were correct.

## 4. Observations

1. V1 achieved the highest overall accuracy of 20%.
2. Removing the output format in V2 reduced overall accuracy to 0%.
3. Removing constraints in V3 did not improve performance.
4. The model frequently predicted Technical and Medium, showing difficulty distinguishing different ticket categories and priorities.
5. The complete system prompt provided clearer instructions, but the small model still struggled with accurate classification.

## 5. Conclusion

This experiment demonstrates that system prompt structure can influence LLM classification performance. Role, task, tone, constraints, and output format help guide model responses. However, prompt design alone does not guarantee high accuracy, especially when using a small language model. Few-shot prompting can be explored next to improve classification performance.

## 6. Files

- `prompts/v1.txt` – Complete system prompt.
- `prompts/v2.txt` – Prompt without output format.
- `prompts/v3.txt` – Prompt without constraints.
- `tickets.csv` – Customer-support ticket dataset.
- `system_prompt_experiment.py` – Experiment implementation.
- `zero_shot_results.csv` – Generated experiment results.
- `README.md` – Project documentation.

## 7. Technologies Used

- Python 3.13
- Hugging Face Transformers
- Qwen 2.5 0.5B Instruct
- CSV
- PowerShell
