import os
import json
from src.parser import PDFIngestionEngine
from src.tools import ClinicalAgentTools
from src.agent import DischargeSummaryAgent
from dotenv import load_dotenv

load_dotenv()


def main():
    # 1. Setup API Key
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    if not GEMINI_API_KEY:
        print("ERROR: GEMINI_API_KEY environment variable not set.")
        return

    # 2. File Ingestion
    input_file = os.path.join("data", "patient_2.pdf")
    print(f"Step 1: Reading {input_file}...")

    parser = PDFIngestionEngine(input_file)
    try:
        raw_text = parser.extract_text()
    except Exception as e:
        print(f"Fatal Error reading PDF: {str(e)}")
        return

    # 3. Initialize Tools and Agent
    print("Step 2: Initializing Agent and Tools...")
    tools = ClinicalAgentTools(raw_text)
    agent = DischargeSummaryAgent(tools, api_key=GEMINI_API_KEY)

    # 4. Run Loop
    print("Step 3: Running ReAct Loop...")
    output_results = agent.run_agent_loop()

    # 5. Output Trace Logs (Creates the traces directory if it doesn't exist)
    print("Step 4: Compiling outputs...")
    os.makedirs("traces", exist_ok=True)
    with open("traces/patient_2_trace.json", "w", encoding="utf-8") as trace_file:
        json.dump(output_results["trace_logs"], trace_file, indent=2)
    print("✓ Saved traces/patient_2_trace.json")

    # 6. Output Markdown Draft
    draft = output_results["draft_summary"]
    flags = output_results["escalation_flags"]

    markdown_output = f"""# CLINICAL DISCHARGE SUMMARY DRAFT (PRE-REVIEW)
*CRITICAL NOTICE: Automated Agent Draft. Requires Physician Validation.*

## ⚠️ CLINICAL ESCALATION FLAGS ({len(flags)})
"""
    if flags:
        for flag in flags:
            markdown_output += f"- **Alert:** {flag['issue']}\n"
    else:
        markdown_output += "- No automated escalations generated.\n"

    markdown_output += f"""
---
## 1. Demographics
{draft.get('demographics') or '[PENDING CLINICIAN RECONCILIATION]'}

## 2. Diagnoses
{draft.get('diagnoses') or '[PENDING CLINICIAN RECONCILIATION]'}

## 3. Hospital Course
{draft.get('hospital_course') or '[PENDING CLINICIAN RECONCILIATION]'}

## 4. Medication Reconciliation
{draft.get('medication_reconciliation') or '[PENDING CLINICIAN RECONCILIATION]'}

## 5. Follow-Up & Pending Labs
{draft.get('follow_up_and_pending_labs') or '[PENDING CLINICIAN RECONCILIATION]'}
"""

    with open("output_patient_2.md", "w", encoding="utf-8") as doc_file:
        doc_file.write(markdown_output)
    print("✓ Saved output_patient_2.md")


if __name__ == "__main__":
    main()
