from groq import Groq
from dotenv import load_dotenv
import os
import time

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ── TOKEN TRACKING ────────────────────────────────────────────────
token_log = {"input": 0, "output": 0, "calls": 0}

def reset_token_log():
    token_log["input"]  = 0
    token_log["output"] = 0
    token_log["calls"]  = 0

# ── MODEL FALLBACK CHAIN ──────────────────────────────────────────
MODELS = [
    "llama-3.3-70b-versatile",    # primary
    "llama-3.1-8b-instant",       # fallback 1 — 128k context, still active
    "mixtral-8x7b-32768",         # fallback 2
    "gemma2-9b-it",               # fallback 3
]

def call_gemini(system_prompt: str, user_message: str, retries: int = 3) -> str:
    last_error = None

    for model in MODELS:
        for attempt in range(retries):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user",   "content": user_message}
                    ],
                    temperature=0.7
                )
                if response.usage:
                    token_log["input"]  += response.usage.prompt_tokens
                    token_log["output"] += response.usage.completion_tokens
                    token_log["calls"]  += 1

                return response.choices[0].message.content

            except Exception as e:
                last_error = e
                err = str(e).lower()
                if "rate_limit" in err or "quota" in err:
                    if attempt < retries - 1:
                        print(f"  Rate limit on {model}, waiting 15s... (attempt {attempt+1})")
                        time.sleep(15)
                    else:
                        print(f"  {model} exhausted, trying next model...")
                        break
                else:
                    raise

    raise last_error