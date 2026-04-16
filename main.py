from dotenv import load_dotenv
import os
import json
from groq import Groq
import csv
import time

"""
Email Generation Assistant with Self-Evaluation

Features:
- Two prompt strategies (V1: detailed, V2: concise)
- Custom metrics:
    1. Fact Recall
    2. Length Constraint
    3. Structural Completeness
    4. LLM-based Semantic Score
- Composite scoring
- Retry handling for API calls
- CSV output for analysis
"""

start = time.time()

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def build_prompt1(intent, facts, tone, recipient, sender):
    facts_text = "\n".join([f"- {fact}" for fact in facts])
    return f"""
You are a professional email assistant.

Write a complete email.

Recipient: {recipient}
Sender: {sender}

Intent: {intent}

Facts:
{facts_text}

Tone: {tone}

Rules:
- Include ALL facts
- No assumptions
- 120–150 words
- Professional tone
- Add subject

Output:
Subject:
Email:
"""

def build_prompt2(intent, facts, tone, recipient, sender):
    facts_text = "\n".join([f"- {fact}" for fact in facts])
    return f"""
You are a strict email generator.

Write a SHORT email.

Intent: {intent}
Facts:
{facts_text}
Tone: {tone}

Rules:
- Max 100 words
- No extra information
- Be very direct
- Add subject

Output:
Subject:
Email:
"""

def generate_email(prompt):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

def generate_with_retry(prompt, retries=2):
    for _ in range(retries):
        try:
            return generate_email(prompt)
        except Exception:
            time.sleep(1)
    return "ERROR !!! "

def fact_score(facts, email):
    email = email.lower()
    score = 0
    for fact in facts:
        words = fact.lower().split()
        match = sum(1 for w in words if w in email)
        if match / len(words) > 0.6:
            score += 1
    return score / len(facts)

def length_score(email):
    words = len(email.split())
    if words <= 150:
        return 1.0
    elif words <= 200:
        return 0.7
    return 0.4

def structure_score(email):
    email = email.lower()
    score = 0
    if "subject:" in email:
        score += 0.3
    if "dear" in email:
        score += 0.3
    if any(x in email for x in ["regards", "sincerely", "thank you"]):
        score += 0.4
    return score

def judge_email(generated, reference):
    prompt = f"""
Compare the generated email with the reference email.

Evaluate overall quality.

Return JSON:
{{"score": number}}

Generated:
{generated}

Reference:
{reference}
"""
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )

    try:
        return json.loads(response.choices[0].message.content)["score"]
    except Exception as e:
        print("Judge parsing failed:", e)
        return 0

test_cases = [
    {
        "intent": "Follow up after meeting",
        "facts": ["Meeting on April 10", "Project timeline discussed", "Confirm by April 20"],
        "tone": "formal",
        "reference": "Follow-up on April 10 meeting. Confirm timeline by April 20."
    },
    {
        "intent": "Request leave",
        "facts": ["Leave May 1-5", "Family function", "Work handed over"],
        "tone": "polite",
        "reference": "Request leave May 1-5 due to family function."
    },
    {
        "intent": "Apology for delay",
        "facts": ["2 day delay", "Unexpected issue", "Submit tomorrow"],
        "tone": "empathetic",
        "reference": "Apology for delay due to issue. Report by tomorrow."
    },
    {
        "intent": "Deadline reminder",
        "facts": ["Deadline April 30", "Pending submission", "Urgent"],
        "tone": "urgent",
        "reference": "Reminder about April 30 deadline."
    },
    {
        "intent": "Project kickoff",
        "facts": ["Kickoff May 1", "Team introduction", "Next steps"],
        "tone": "formal",
        "reference": "Project kickoff scheduled May 1."
    },
    {
        "intent": "Appreciation",
        "facts": ["Great work", "Met deadline", "Client satisfied"],
        "tone": "appreciative",
        "reference": "Appreciation for good work."
    },
    {
        "intent": "Complaint",
        "facts": ["Service delay", "Poor response", "Need resolution"],
        "tone": "firm",
        "reference": "Complaint about service delay."
    },
    {
        "intent": "Onboarding",
        "facts": ["Welcome", "Start date May 1", "Documents needed"],
        "tone": "friendly",
        "reference": "Welcome email with start date."
    },
    {
        "intent": "Resignation",
        "facts": ["Last working day May 30", "Gratitude", "Smooth handover"],
        "tone": "professional",
        "reference": "Resignation with last working day."
    },
    {
        "intent": "Meeting invite",
        "facts": ["Meeting April 25", "Discuss roadmap", "Join link"],
        "tone": "formal",
        "reference": "Meeting invite April 25."
    }
]

results = []

for case in test_cases:
    prompt_v1 = build_prompt1(case["intent"], case["facts"], case["tone"], "Client", "AI Assistant")
    prompt_v2 = build_prompt2(case["intent"], case["facts"], case["tone"], "Client", "AI Assistant")

    email_v1 = generate_with_retry(prompt_v1)
    email_v2 = generate_with_retry(prompt_v2)

    for version, email in [("v1", email_v1), ("v2", email_v2)]:

        if email == "ERROR":
            fs = ls = ss = js = final = 0
        else:
            fs = fact_score(case["facts"], email)
            ls = length_score(email)
            ss = structure_score(email)
            js = judge_email(email, case["reference"])

            final = (0.3 * fs + 0.2 * ls + 0.2 * ss + 0.3 * (js / 10 if js else 0))

        results.append({
            "intent": case["intent"],
            "version": version,
            "fact_score": fs,
            "length_score": ls,
            "structure_score": ss,
            "judge_score": js,
            "composite_score": final,
            "model": "llama-3.1-8b-instant"
        })

        print(f"{case['intent']} ({version}) → Score: {round(final, 2)}")

avg_final = sum(r["composite_score"] for r in results) / len(results)

v1_scores = [r["composite_score"] for r in results if r["version"] == "v1"]
v2_scores = [r["composite_score"] for r in results if r["version"] == "v2"]

print("\n__________ OVERALL RESULT __________")
print(f"Avg Final Score: {round(avg_final, 2)}")
print(f"Prompt V1 Avg: {round(sum(v1_scores)/len(v1_scores), 2)}")
print(f"Prompt V2 Avg: {round(sum(v2_scores)/len(v2_scores), 2)}")
print("Execution Time:", round(time.time() - start, 2), "seconds")

file_path = os.path.join("results", "results.csv")

with open(file_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)