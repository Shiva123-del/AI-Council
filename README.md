# AI Council — Multi-Agent LLM Debate System

**Four AI agents debate your question out loud, and an AI judge delivers the verdict.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Try%20it%20on%20Render-brightgreen)](https://ai-council-2jav.onrender.com)

**Live demo:** https://ai-council-2jav.onrender.com (free hosting, so the first load can take about a minute while it wakes up)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Gradio](https://img.shields.io/badge/UI-Gradio%206-orange)
![OpenAI](https://img.shields.io/badge/LLMs-OpenAI%20API-black)

![AI Council](assets/thumbnail.png)

---

## What it does

Ask one AI a question and you get one point of view. AI Council gives you a
**round-table debate** instead:

1. You type any question, for example *"Should India make AI education compulsory in schools?"*
2. Four role-based AI agents discuss it in turn. Each agent **reads what the
   others said** and responds to it, so it is a real debate, not four separate answers.
3. Each agent **speaks in its own voice**, with captions that appear word by word in sync with the audio.
4. After Round 1 you choose: **continue to Round 2** (the agents answer the criticism) or **go straight to the verdict**.
5. The **Final Judge** weighs the whole debate and names the strongest insights, the key risks and a clear verdict.

Letting agents critique each other gives far more balanced answers than a single prompt.

![Debate in progress](assets/debate_ui.jpg)

## The council

| Agent | Model | Role |
|---|---|---|
| **Researcher** | `gpt-4o-mini` | Opens the debate with facts, context and arguments |
| **Domain Expert** | `gpt-4.1-mini` | Adds a practical, real-world industry view |
| **Critical Analyst** | `gpt-5-nano` | Challenges assumptions, finds weak points and risks |
| **Final Judge** | `gpt-5-mini` | Weighs the full debate and delivers the verdict |

Each agent uses a different model chosen for its role, and a different
text-to-speech voice (`gpt-4o-mini-tts`).

## Debate flow

```
            Your question
                  │
     ┌────────────▼────────────┐
     │  ROUND 1                │
     │  Researcher  → opening  │
     │  Domain Expert → builds │
     │  Critical Analyst → challenges both
     └────────────┬────────────┘
                  │  you decide
        ┌─────────┴──────────┐
        ▼                    ▼
   ROUND 2              FINAL JUDGMENT
   Researcher replies   Judge rules on Round 1
   Expert replies
   Judge rules on both rounds
```

## Engineering highlights

- **Pipelining for speed:** the moment one speaker's text is ready, the next
  speaker starts writing while the current voice is still playing, so there is
  almost no waiting between speakers.
- **Speculative prefetch:** while the Analyst speaks, both possible next moves
  (Round 2 or the verdict) are prepared in the background, so your choice starts instantly.
- **Synced voice and captions:** the browser decodes the audio with the Web Audio
  API, reveals words in step with playback, and animates each avatar's mouth with
  the real loudness of the voice.
- **One state machine** drives the whole debate, with background threads for
  text and voice generation and in-memory audio (no files left on disk).
- **Safe public demo:** optional daily usage caps (total and per visitor) and a
  question length limit keep API costs under control.

## Tech stack

Python · OpenAI API (Responses API + Text-to-Speech) · Gradio 6 · HTML/CSS/JavaScript (Web Audio API) · ThreadPoolExecutor

## Run it yourself

```bash
git clone https://github.com/Shiva123-del/AI-Council.git
cd AI-Council
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-..." > .env
python app.py
```

Then open http://127.0.0.1:7860, type a question and click **CONVENE THE COUNCIL**.

### Optional settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `7860` | Port for the web app |
| `DAILY_DEBATE_LIMIT` | `0` (unlimited) | Max debates per day for all visitors together |
| `VISITOR_DAILY_LIMIT` | `0` (unlimited) | Max debates per day per visitor |
| `SPECULATIVE_PREFETCH` | `1` | Set to `0` to skip preparing both next moves (saves cost) |

## Author

**Shivam Kumar Choudhary** — Generative AI Engineer
[LinkedIn](https://www.linkedin.com/in/shivam-kumar-choudhary-679164257) · [GitHub](https://github.com/Shiva123-del) · [Hugging Face](https://huggingface.co/shivkrchy9876)
