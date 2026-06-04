import json


class ClinicalAgentTools:
    def __init__(self, raw_patient_context: str):
        self.context = raw_patient_context
        self.flags = []

    def search_patient_records(self, query_keyword: str) -> str:
        """
        Queries specific targeted segments from the ingested raw text records.
        """
        lines = self.context.split('\n')
        matching_snippets = []
        # Return a window of context around the keyword
        for i, line in enumerate(lines):
            if query_keyword.lower() in line.lower():
                start = max(0, i - 2)
                end = min(len(lines), i + 3)
                snippet = "\n".join(lines[start:end])
                matching_snippets.append(snippet)

        if not matching_snippets:
            return f"No direct lines found containing keyword: '{query_keyword}'"
        # Cap to prevent context bloat
        return "\n...\n".join(matching_snippets[:5])

    def lookup_drug_interactions(self, medications_json: str) -> str:
        """
        Mock Tool: Simulates an external database check for drug-drug interactions 
        and high-risk clinical contraindications.
        """
        try:
            meds = json.loads(medications_json)
        except:
            # Fallback if the agent just passes a comma-separated string
            meds = [{"name": m.strip()} for m in medications_json.split(',')]

        med_names = [m.get("name", str(m)).upper() for m in meds]
        alerts = []

        # Hardcoded clinical safety check based on Patient 2's specific data
        if any("LOPIRAMIDE" in m for m in med_names) or any("LOPERAMIDE" in m for m in med_names):
            alerts.append(
                "CRITICAL WARNING: LOPIRAMIDE (anti-motility) identified. "
                "Contraindicated if patient has active colitis findings or bacterial gastroenteritis. "
                "Risk of toxic megacolon."
            )

        if len(alerts) > 0:
            return "\n".join(alerts)
        return "No severe drug-drug interactions found in standard database."

    def log_clinical_escalation(self, section: str, conflict_description: str) -> str:
        """
        Actionable tool for recording contradictions, missing data, or safety risks.
        """
        escalation_entry = {
            "section": section,
            "issue": conflict_description
        }
        self.flags.append(escalation_entry)
        return f"Successfully logged clinical safety alert for section: {section}."
