# AI Soil Advisor

AI Soil Advisor is a guardrailed soil-health advisory app for Indian farmers. It converts soil test values into a validated soil report, NPK fertiliser recommendations, fertiliser product quantities, cost estimates, regional-language output, chatbot follow-up support, and a downloadable text report.

## OpenAI Build Week Submission

**Track:** Apps for your life

This project fits the track because it is a practical consumer app for everyday agricultural decision-making. It helps farmers understand soil reports, avoid invalid recommendations, estimate fertiliser cost, and access advice in regional languages.

## What It Does

- Validates required farm details before report generation.
- Blocks unrealistic soil values such as impossible pH readings.
- Classifies pH and NPK status using deterministic agronomic rules.
- Uses an LLM for farmer-friendly report explanation and chatbot support.
- Normalizes AI output so report text cannot contradict rule-based NPK logic.
- Calculates NPK fertiliser doses using deterministic rules.
- Converts nutrient doses into fertiliser product quantities and estimated cost.
- Displays a product-wise cost breakdown chart.
- Supports regional-language UI/report/chat flows.
- Provides agricultural vocabulary explanations.
- Downloads the final advisory report as `soil-health-report.txt`.

## Why It Is More Than a Chatbot

The core design is a guardrailed AI pipeline:

```text
User input
  -> Required-field validation
  -> Soil value validation
  -> Rule-based soil interpretation
  -> AI report generation
  -> Report normalization and guardrails
  -> Deterministic fertiliser recommendation
  -> Product quantity and cost estimation
  -> Translation, chatbot, and report download
```

Critical calculations are not left to the LLM. The LLM explains and interacts; deterministic rules validate inputs, classify nutrients, calculate NPK doses, and estimate costs.

## How Codex and GPT-5.6 Accelerated the Project

Codex with GPT-5.6 was used as the primary development assistant to inspect, debug, refactor, and verify the project.

Key areas where Codex accelerated development:

- Found and fixed report generation failures caused by malformed AI JSON.
- Added robust parsing, cleanup, fallback reports, and normalized output structures.
- Identified unsafe AI hallucinations in agronomic recommendations.
- Added deterministic NPK classification so report text and fertiliser tables stay consistent.
- Added validation for unrealistic values like `pH = 0.2`.
- Added required-field validation for crop, soil type, state, farm size, and season.
- Fixed language switching so the complete UI updates, not only the report/chat text.
- Added Google Translator based UI translation fallback with LLM fallback.
- Added report download as a `.txt` file.
- Fixed the fertiliser cost chart by grouping and sorting product-cost data explicitly.
- Updated dependencies and setup instructions.
- Repeatedly ran Python compile checks after changes.

The main engineering decision made with Codex was to use the LLM only for explanation and conversation, while keeping safety-critical agronomy logic deterministic and auditable.

## Tech Stack

- **Frontend:** Streamlit
- **Language:** Python
- **LLM API:** Groq OpenAI-compatible API
- **LLM Model:** `llama-3.1-8b-instant`
- **Data handling:** pandas
- **Translation:** deep-translator Google Translator with LLM fallback
- **Environment variables:** python-dotenv

## Setup

### 1. Get the project

Open or download this repository from your individual GitHub submission page:

```text
https://github.com/SinchuP/ai-soil-advisor-openai
```

Then open a terminal in the project root directory.

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=gsk_your_key_here
```

Do not commit `.env`.

### 5. Run the app

```bash
streamlit run app.py
```

If `streamlit` is not found:

```bash
python -m streamlit run app.py
```

## Demo Input 1

Use this for a predictable successful demo:

```text
Crop: Rice
Soil Type: Sandy Loam
State / Region: Karnataka
Farm Size: 1.5
Season: Kharif (June-Nov)

pH: 6.4
EC: 0.35
Organic Carbon: 0.62

Nitrogen: 120
Phosphorus: 8
Potassium: 80

Calcium: 6
Magnesium: 2

Zinc: 0.8
Iron: 5
Manganese: 4
Copper: 0.4
Boron: 0.6
Sulphur: 12
```

Expected results:

- Report generates successfully.
- pH is suitable.
- Nitrogen is deficient.
- Phosphorus is deficient.
- Potassium is deficient.
- Fertiliser recommendation table shows N, P, and K recommendations.
- Fertiliser calculator estimates product quantities and a total cost around Rs. 14,500-15,000 for 1.5 acres.
- Cost breakdown chart displays product-wise cost.
- Report can be downloaded as `soil-health-report.txt`.

## Demo Input 2

```text
Crop: Tomato
Soil Type: Loamy
State / Region: Maharashtra
Farm Size: 2.0
Season: Rabi (Nov-Apr)

pH: 7.8
EC: 0.85
Organic Carbon: 0.42

Nitrogen: 310
Phosphorus: 18
Potassium: 95

Calcium: 8
Magnesium: 3

Zinc: 0.55
Iron: 4.8
Manganese: 3.2
Copper: 0.7
Boron: 0.35
Sulphur: 9
```

Expected results:

- Nitrogen is excess, so nitrogen fertiliser products are skipped.
- Phosphorus is adequate with maintenance dose.
- Potassium is deficient.
- Organic carbon should be treated as low.

## Validation Test

Try this invalid value:

```text
pH: 0.2
```

Expected result:

The system blocks report generation and asks the user to correct the pH value.

## Data Sources

- ICAR fertiliser recommendation principles
- FAO soil health guidance
- Soil Health Card scheme norms, Government of India
- Crop recommendation dataset used for model training and dashboard metrics

## License

This project includes a repository license. See the license file for terms.
