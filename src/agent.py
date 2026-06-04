import json
import google.generativeai as genai
from .tools import ClinicalAgentTools


class DischargeSummaryAgent:
    def __init__(self, tools: ClinicalAgentTools, api_key: str):
        self.tools = tools
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-1.5-flash')
        self.max_steps = 10  # Hard iteration cap
        self.trace_history = []

    def run_agent_loop(self) -> dict:
        current_step = 1

        summary_state = {
            "demographics": None,
            "diagnoses": None,
            "hospital_course": None,
            "medication_reconciliation": None,
            "follow_up_and_pending_labs": None
        }

        current_plan = (
            "1. Extract patient demographics and admission/discharge dates.\n"
            "2. Identify principal and secondary diagnoses (check for conflicts between ER and Ward).\n"
            "3. Reconcile admission vs discharge medications and check for interactions.\n"
            "4. Summarize hospital course and identify any pending labs."
        )

        while current_step <= self.max_steps:
            print(f"Executing Agent Step {current_step}/{self.max_steps}...")

            prompt = f"""
            You are a strict, non-fabricating clinical agent tasked with drafting a discharge summary.
            
            Current Draft State:
            {json.dumps(summary_state, indent=2)}
            
            Active Plan:
            {current_plan}
            
            Available Tools:
            - search_patient_records(query_keyword: str) -> Returns document snippets.
            - lookup_drug_interactions(medications_json: str) -> Checks safety risks (pass a JSON list of dicts with a 'name' key, or a comma-separated string).
            - log_clinical_escalation(section: str, conflict_description: str) -> Use if fields are conflicting, missing, or high risk.
            
            CORE GUARDRAIL: Do not invent facts. If a detail is missing, unstated, or conflicting, you MUST call 'log_clinical_escalation' and set the field value explicitly to "[PENDING CLINICIAN RECONCILIATION]". 
            
            Respond strictly in the following JSON format:
            {{
                "reasoning": "Your step-by-step thoughts",
                "tool_to_call": "name_of_tool" or null,
                "tool_input": "argument_string" or null,
                "updated_plan": "Revised strategy for next steps",
                "extracted_section_update": {{
                    "section_name": "key_from_draft_state",
                    "content": "Markdown formatted summary content"
                }} (or null)
            }}
            """

            try:
                response = self.model.generate_content(
                    prompt,
                    generation_config={
                        "response_mime_type": "application/json"}
                )
                response_data = json.loads(response.text)
            except Exception as e:
                error_trace = f"Failed parsing LLM response. Error: {str(e)}"
                print(error_trace)
                self.trace_history.append(
                    {"step": current_step, "error": error_trace})
                current_step += 1
                continue

            tool_name = response_data.get("tool_to_call")
            tool_arg = response_data.get("tool_input")
            tool_output = "No tool invoked."

            if tool_name:
                try:
                    if tool_name == "search_patient_records":
                        tool_output = self.tools.search_patient_records(
                            tool_arg)
                    elif tool_name == "lookup_drug_interactions":
                        tool_output = self.tools.lookup_drug_interactions(
                            str(tool_arg))
                    elif tool_name == "log_clinical_escalation":
                        tool_output = self.tools.log_clinical_escalation(
                            "Escalation", str(tool_arg))
                except Exception as tool_err:
                    tool_output = f"Tool failure: {str(tool_err)}"

            step_trace = {
                "step": current_step,
                "reasoning": response_data.get("reasoning"),
                "tool_chosen": tool_name,
                "inputs": tool_arg,
                "result": tool_output,
                "next_decision_plan": response_data.get("updated_plan")
            }
            self.trace_history.append(step_trace)

            section_update = response_data.get("extracted_section_update")
            if section_update and isinstance(section_update, dict):
                target_sec = section_update.get("section_name")
                if target_sec in summary_state:
                    summary_state[target_sec] = section_update.get("content")

            if response_data.get("updated_plan"):
                current_plan = response_data.get("updated_plan")

            if all(v is not None for v in summary_state.values()) and not tool_name:
                print("All draft summary sections completed.")
                break

            current_step += 1

        return {
            "draft_summary": summary_state,
            "escalation_flags": self.tools.flags,
            "trace_logs": self.trace_history
        }
