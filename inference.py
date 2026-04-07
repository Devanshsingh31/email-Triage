import os
from openai import OpenAI
from env.email_env import EmailEnv
from env.models import Action

client = OpenAI(
    api_key=os.getenv("HF_TOKEN"),
    base_url=os.getenv("API_BASE_URL")
)

MODEL = os.getenv("MODEL_NAME")

def run():

    env = EmailEnv()
    obs = env.reset()

    total_reward = 0

    for step in range(3):

        prompt = f"""
You are an email assistant.

Goal: {obs.goal}

Emails:
{obs.emails}

Instructions:
- If classification → output comma-separated labels
- If prioritization → output high/low per email
- If reply → write a short professional reply

ONLY return answer. No explanation.
"""

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=100
        )

        output = response.choices[0].message.content.strip()

        action = Action(action_type="auto", content=output)

        obs, reward, done, _ = env.step(action)
        total_reward += reward

        if done:
            break

    print("Final Score:", total_reward / 3)

if __name__ == "__main__":
    run()