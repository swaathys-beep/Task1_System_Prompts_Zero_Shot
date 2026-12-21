
import csv
import re
import time
import torch
from transformers import pipeline

# ==========================================
# 1. LOAD MODEL
# ==========================================

print("Loading Qwen instruction model...")

classifier = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-0.5B-Instruct",
    device=-1
)

print("Model loaded successfully!")


# ==========================================
# 2. LOAD TICKETS
# ==========================================

with open("tickets.csv", "r", encoding="utf-8") as file:
    tickets = list(csv.DictReader(file))


# ==========================================
# 3. PROMPT VERSIONS
# ==========================================

versions = ["v1", "v2", "v3"]

categories = ["Account", "Billing", "Technical", "General"]
priorities = ["High", "Medium", "Low"]


# ==========================================
# 4. EXTRACT PREDICTIONS
# ==========================================

def extract_prediction(text):

    category_match = re.search(
        r"Category\s*:\s*(Account|Billing|Technical|General)",
        text,
        re.IGNORECASE
    )

    priority_match = re.search(
        r"Priority\s*:\s*(High|Medium|Low)",
        text,
        re.IGNORECASE
    )

    category = (
        category_match.group(1).title()
        if category_match else "Unknown"
    )

    priority = (
        priority_match.group(1).title()
        if priority_match else "Unknown"
    )

    return category, priority


# ==========================================
# 5. RUN EXPERIMENTS
# ==========================================

all_results = []

for version in versions:

    print(f"\n===== TESTING {version.upper()} =====")

    with open(
        f"prompts/{version}.txt",
        "r",
        encoding="utf-8"
    ) as file:
        system_prompt = file.read()

    correct = 0
    start_time = time.time()

    for ticket in tickets:

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": (
                    "Classify this customer-support ticket.\n"
                    "Ticket: " + ticket["ticket"] +
                    "\nReturn your category and priority."
                )
            }
        ]

        output = classifier(
            messages,
            max_new_tokens=80,
            do_sample=False
        )

        generated = output[0]["generated_text"][-1]["content"]

        predicted_category, predicted_priority = (
            extract_prediction(generated)
        )

        category_correct = (
            predicted_category == ticket["correct_category"]
        )

        priority_correct = (
            predicted_priority == ticket["correct_priority"]
        )

        if category_correct and priority_correct:
            correct += 1

        print(
            f"Ticket {ticket['ticket_id']}: "
            f"Category={predicted_category}, "
            f"Priority={predicted_priority}"
        )

        all_results.append({
            "version": version,
            "ticket_id": ticket["ticket_id"],
            "predicted_category": predicted_category,
            "correct_category": ticket["correct_category"],
            "predicted_priority": predicted_priority,
            "correct_priority": ticket["correct_priority"],
            "category_correct": category_correct,
            "priority_correct": priority_correct,
            "both_correct": category_correct and priority_correct
        })

    accuracy = (correct / len(tickets)) * 100
    elapsed = time.time() - start_time

    print(f"\n{version.upper()} Accuracy: {accuracy:.2f}%")
    print(f"Training/Inference Time: {elapsed:.2f} seconds")


# ==========================================
# 6. SAVE RESULTS
# ==========================================

with open(
    "zero_shot_results.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=all_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(all_results)


# ==========================================
# 7. FINAL ACCURACY SUMMARY
# ==========================================

print("\n===== FINAL ZERO-SHOT COMPARISON =====")

for version in versions:

    version_results = [
        row for row in all_results
        if row["version"] == version
    ]

    correct = sum(
        row["both_correct"] for row in version_results
    )

    category_correct = sum(
        row["category_correct"] for row in version_results
    )

    priority_correct = sum(
        row["priority_correct"] for row in version_results
    )

    print(
        f"{version.upper()}: "
        f"Overall={correct}/10 ({correct * 10}%), "
        f"Category={category_correct}/10, "
        f"Priority={priority_correct}/10"
    )

print("\nResults saved to zero_shot_results.csv")
print("===== EXPERIMENT COMPLETED =====")
