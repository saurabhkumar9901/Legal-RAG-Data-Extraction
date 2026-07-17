"""
Pydantic Models for Legal Document Schema (Pydantic v2)
Defines the strict JSON schema for legal document extraction with validation
"""

from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import List, Optional, Any, Literal
from datetime import date
import re

FILING_NUMBER_PATTERNS = [
    # Supreme Court patterns
    r"Civil Appeal Nos?\.?\s*\d+(?:-\d+)?\s+of\s+\d{4}",
    r"Criminal Appeal Nos?\.?\s*\d+(?:-\d+)?\s+of\s+\d{4}",
    r"SLP\s*\([Cc](?:ivil)?\)\s*No\.?\s*\d+\s+of\s+\d{4}",
    r"SLP\s*\([Cc]r(?:l|im)?\.?\)\s*No\.?\s*\d+\s+of\s+\d{4}",
    r"Writ Petition\s*\([Cc](?:ivil)?\)\s*No\.?\s*\d+\s+of\s+\d{4}",
    r"Writ Petition\s*\([Cc]r(?:l|im)?\.?\)\s*No\.?\s*\d+\s+of\s+\d{4}",
    r"Transfer Petition\s*\([Cc](?:ivil)?\)\s*No\.?\s*\d+\s+of\s+\d{4}",
    r"Review Petition\s*\([Cc](?:ivil)?\)\s*No\.?\s*\d+\s+of\s+\d{4}",
    r"Curative Petition\s*\([Cc](?:ivil)?\)\s*No\.?\s*\d+\s+of\s+\d{4}",
    r"Contempt Petition\s*\([Cc](?:ivil)?\)\s*No\.?\s*\d+\s+of\s+\d{4}",

    # High Court patterns — "of YYYY" format
    r"Writ Petition\s*(?:\([A-Za-z.]+\))?\s*No\.?\s*\d+\s+of\s+\d{4}",
    r"W\.P\.?\s*(?:\([A-Za-z.]+\))?\s*No\.?\s*\d+(?:/\d{4})?",
    r"First Appeal\s*No\.?\s*\d+\s+of\s+\d{4}",
    r"Letters Patent Appeal\s*No\.?\s*\d+\s+of\s+\d{4}",
    r"LPA\s*(?:No\.?\s*)?\d+(?:/\d{4})?",
    r"FAO\s*(?:No\.?\s*)?\d+(?:/\d{4})?",
    r"RSA\s*(?:No\.?\s*)?\d+(?:/\d{4})?",
    r"CRL\.?M\.?C\.?\s*(?:No\.?\s*)?\d+(?:/\d{4})?",
    r"Criminal Revision\s*(?:No\.?\s*)?\d+\s+of\s+\d{4}",
    r"CRR\s*(?:No\.?\s*)?\d+(?:/\d{4})?",

    # Tribunal patterns
    r"OA\s*(?:No\.?\s*)?\d+(?:/\d{4})?",
    r"Original Application\s*(?:No\.?\s*)?\d+(?:/\d{4})?",
    r"ITA\s*(?:No\.?\s*)?\d+/[A-Za-z]+/\d{4}",   # ITAT format
    r"CP\s*(?:No\.?\s*)?\d+(?:/\d{4})?",
    r"MA\s*(?:No\.?\s*)?\d+(?:/\d{4})?",
    
    # MANU IDs often treated as reference numbers
    r"MANU/[A-Z]+/\d+/\d{4}",
]

FORMAL_CITATION_PATTERNS = [
    r"\d{4}\s+INSC\s+\d+",                          # 2024 INSC 874
    r"\d{4}\s*:\s*[A-Za-z0-9-]+\s*:\s*\d+(?:\s*-\s*[A-Za-z0-9]+)?",   # 2025:BHC-AUG:17501-DB
    r"\(\d{4}\)\s+\d+\s+SCC\s+\d+",                 # (2019) 4 SCC 225
    r"\d{4}\s+SCC\s+OnLine\s+\w+\s+\d+",            # 2019 SCC OnLine Del 10873
    r"AIR\s+\d{4}\s+(?:SC|[A-Z][a-z]+)\s+\d+",     # AIR 1994 SC 1918
    r"\(\d{4}\)\s+\d+\s+SCR\s+\d+",                 # (2022) 3 SCR 450
    r"\d{4}\s+\(\d+\)\s+[A-Z]+\s+\d+",              # 2022 (3) GLR 123
    r"\d{4}\s+[A-Za-z]+\s+\d+",                     # 2001 ACJ 2059
    r"\[\d{4}\]\s+\d*\s*[A-Za-z.]+\s+\d+",          # [1967] 2 S.C.R. 762, [1931] A.C. 311
    r"[A-Za-z]+\s+\d{4}\s+[A-Za-z]+\s+\d+",         # CDJ 2012 MHC 6525
]

def classify_citation(text: str) -> str:
    """Returns 'FORMAL', 'FILING_NUMBER', or 'UNKNOWN'"""
    for pattern in FORMAL_CITATION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return "FORMAL"
    for pattern in FILING_NUMBER_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return "FILING_NUMBER"
    return "UNKNOWN"

class Precedent(BaseModel):
    citation: Optional[str] = Field(
        default=None,
        description=(
            "Formal published citation: SCC, AIR, INSC, SCC OnLine, ACJ, TNMAC, AWC, A.C., S.C.R., S.C.C., etc. "
            "Includes ALL formats: '2024 INSC 874', '2019 SCC OnLine Del 10873', '[1931] A.C. 311', '[1967] 2 S.C.R. 762'. "
            "Keep ALL citations regardless of origin (Indian, UK, US, etc.). "
            "If not found in the text, set to null."
        )
    )
    case_no: Optional[str] = Field(
        default=None,
        description=(
            "The court registry/docket number of the case, OR a MANU ID. "
            "e.g. 'Civil Appeal No. 2634 of 2013', 'MANU/SC/0118/1961'. "
            "If a MANU ID is present, extract it here."
        )
    )
    case_name: str = Field(
        description=(
            "Full EXACT verbatim name of the cited case as it appears in text. "
            "Do NOT change 'vs.' to 'v.'. Do NOT remove titles like 'Dr.', '& Ors.', etc. "
            "E.g. 'Dr.T.V.Josh vs. Chacko P.M. and others'. "
            "If referred to as '(supra)', resolve to full case name."
        )
    )
    cites_paragraph: Optional[str] = Field(
        default=None,
        description=(
            "If a block quote from the precedent exists, extract ONLY the quoted text itself. "
            "If NO block quote, extract the complete paragraph where the precedent is substantively discussed. "
            "Set to null ONLY if the citation is in a bare numbered/bulleted list with no surrounding discussion. "
            "A parenthetical mention within a substantive paragraph IS valid — extract the full paragraph. "
            "CRITICAL: Do NOT summarise, paraphrase, or truncate."
        )
    )

    from pydantic import model_validator
    @model_validator(mode='after')
    def validate_citation_types(self):
        # Post-processing to enforce regex patterns if LLM got confused
        if self.citation and not self.case_no:
            ctype = classify_citation(self.citation)
            if ctype == "FILING_NUMBER":
                self.case_no = self.citation
                self.citation = None
                
        return self


class GlobalContextSchema(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=True,
        extra="ignore",
    )
    
    BENCH: Optional[str] = Field(default=None, description="The bench composition type in Title Case. E.g. 'Principal Bench', 'Division Bench', 'Single Bench', 'Full Bench'. DO NOT GUESS. 'DB' -> 'Division Bench'. Use null if not explicitly stated.")
    COURT: Optional[str] = Field(default=None, description="The full name of the court as a single string.")
    JUDGE: Optional[list[str]] = Field(default_factory=list, description="Names of judges on the bench.")
    PETITIONER: Optional[list[str]] = Field(default_factory=list, description="Names of petitioners/appellants.")
    RESPONDENT: Optional[list[str]] = Field(default_factory=list, description="Names of respondents.")
    CASE_NUMBER: Optional[list[str]] = Field(default_factory=list, description="Case number(s) (e.g. ['Civil Appeal No. 2634 of 2013']).")
    DOCUMENT_TYPE: Optional[str] = Field(default=None, description="Type of document (e.g. 'JUDGEMENT', 'ORDER').")
    JUDGEMENT_DATE: Optional[str] = Field(default=None, description="Date in DD-MM-YYYY format using hyphens ONLY. PRIORITY: Check near signatures for 'Pronounced on', 'Delivered on', or 'Dated'. DO NOT use 'Reserved on' dates. Example: '03-07-2024'.")
    NEUTRAL_CITATION: Optional[str] = Field(default=None, description="Neutral citation (e.g. '2024 INSC 874'). Must be a single string. Prefer headers/footers.")
    LAWYER_PETITIONER: Optional[list[str]] = Field(default=None, description="Lawyers for petitioner.")
    LAWYER_RESPONDENT: Optional[list[str]] = Field(default=None, description="Lawyers for respondent.")
    SUMMARY: Optional[str] = Field(default=None, description="A concise summary of the case in EXACTLY 2-3 sentences. Cover: (1) what the petitioner sought, (2) the core legal question, (3) the court's finding.")
    RESULT: Optional[str] = Field(default=None, description="Final outcome in one word or short phrase: 'Allowed', 'Dismissed', 'Disposed', 'Remanded', 'Pending', 'Partly Allowed'.")

    from pydantic import field_validator
    @field_validator('*', mode='before')
    @classmethod
    def convert_empty_list_to_none(cls, v: Any) -> Any:
        if isinstance(v, list) and len(v) == 0:
            return None
        if isinstance(v, str):
            return v.strip()
        return v


class ActReference(BaseModel):
    act: str = Field(description="The name of the act, code, rule, or regulation, including the year. E.g. 'Army Act, 1950', 'Army Rules', 'Cr.P.C'")
    sections: Optional[list[str]] = Field(default=None, description="List of specific sections/rules/paras cited from this act/rule. E.g. ['63', 'AR-22']. Leave empty if no specific section is cited.")
    
    from pydantic import field_validator
    @field_validator('*', mode='before')
    @classmethod
    def convert_empty_list_to_none(cls, v: Any) -> Any:
        if isinstance(v, list) and len(v) == 0:
            return None
        if isinstance(v, str):
            return v.strip()
        return v

class CitationSchema(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=True,
        extra="ignore",
    )
    PRECEDENTS: Optional[list[Precedent]] = Field(default_factory=list, description="List of legal precedents cited.")
    ACTS: Optional[list[ActReference]] = Field(default_factory=list, description="List of acts/rules/regulations referenced. Extract ONLY acts directly cited or relied upon.")
    PETITIONER: Optional[list[str]] = Field(default_factory=list, description="Names of petitioners/appellants found in this chunk.")
    RESPONDENT: Optional[list[str]] = Field(default_factory=list, description="Names of respondents found in this chunk.")
    LAWYER_PETITIONER: Optional[list[str]] = Field(default_factory=list, description="Lawyers for petitioner found in this chunk.")
    LAWYER_RESPONDENT: Optional[list[str]] = Field(default_factory=list, description="Lawyers for respondent found in this chunk.")
    JUDGE: Optional[list[str]] = Field(default_factory=list, description="Names of judges found in this chunk.")


class LegalExtraction(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=True,
        extra="ignore",
    )
    
    BENCH: Optional[str] = Field(
        default=None,
        description="The bench composition type in Title Case. E.g. 'Division Bench', 'Single Bench', 'Full Bench'. Use null if not mentioned."
    )
    COURT: Optional[str] = Field(
        default=None,
        description=(
            "The full name of the court as a single string. "
            "If a bench location is mentioned (e.g. 'Bench at Aurangabad'), append it: "
            "'HIGH COURT OF JUDICATURE AT BOMBAY, BENCH AT AURANGABAD'. Do NOT split into a list."
        )
    )
    JUDGE: Optional[list[str]] = Field(
        default_factory=list,
        description=(
            "Names of judges on the bench. One name per entry. "
            "Strip ALL titles: Hon'ble, Justice, J., JJ., Mr., Ms., Dr., Sr. "
            "Output only the clean name e.g. ['Manish Pitale', 'Y G Khobragade']. "
            "Remove internal spaces around dots in initials (e.g. 'Y . G.' → 'Y G')."
        )
    )
    PETITIONER: Optional[list[str]] = Field(
        default_factory=list,
        description=(
            "Names of petitioners/appellants. One name per entry. "
            "Strip ALL titles (Mr., Ms., Smt., Shri, Dr.). "
            "Clean internal spacing (e.g. 'P . K. Singh' → 'P K Singh')."
        )
    )
    RESPONDENT: Optional[list[str]] = Field(
        default_factory=list,
        description=(
            "Names of respondents/defendants. One name per entry. "
            "Strip ALL titles. Clean internal spacing."
        )
    )
    PRECEDENTS: Optional[list[Precedent]] = Field(
        default_factory=list,
        description="All legal precedents cited in the document. Each cited case = one entry."
    )
    LAWYER_PETITIONER: Optional[list[str]] = Field(
        default_factory=list,
        description=(
            "Names of advocates/lawyers representing the petitioner. "
            "Strip ALL titles and ranks: Mr., Ms., Adv., Sr. Adv., Gp Capt, Dr., etc. "
            "Clean internal spacing in names (e.g. 'P . K. Roy' → 'P K Roy')."
        )
    )
    LAWYER_RESPONDENT: Optional[list[str]] = Field(
        default_factory=list,
        description=(
            "Names of advocates/lawyers representing the respondent. "
            "Strip ALL titles and ranks. Clean internal spacing."
        )
    )
    NEUTRAL_CITATION: Optional[str] = Field(
        default=None,
        description=(
            "The neutral citation assigned to this judgment. "
            "Neutral citations follow court-specific colon-separated patterns:\n"
            "- Supreme Court:   YYYY:INSC:N          e.g. '2024:INSC:874'\n"
            "- Bombay HC:       YYYY:BHC:N or YYYY:BHC-[BENCH]:N-[TYPE]  "
            "                   e.g. '2025:BHC-AUG:17501-DB'\n"
            "- Delhi HC:        YYYY:DHC:N            e.g. '2024:DHC:4521'\n"
            "- Allahabad HC:    YYYY:AHC:N            e.g. '2024:AHC:7823'\n"
            "- Madras HC:       YYYY:TNHC:N           e.g. '2024:TNHC:1234'\n"
            "- Calcutta HC:     YYYY:CALHC:N          e.g. '2024:CALHC:892'\n"
            "- Kerala HC:       YYYY:KER:N            e.g. '2024:KER:5231'\n"
            "Bench suffix: -DB (Division Bench), -FB (Full Bench), -SB (Single Bench).\n"
            "This is a SINGLE STRING. Output null if genuinely not present in the text."
        )
    )
    CASE_NUMBER: Optional[list[str]] = Field(
        default_factory=list,
        description="The case number(s) of the CURRENT document only (e.g. ['WRIT PETITION NO. 7594 OF 2025']). Do NOT include case numbers from cited precedents."
    )
    DOCUMENT_TYPE: Optional[str] = Field(
        default=None,
        description="The type of document: 'JUDGMENT', 'ORDER', 'INTERIM ORDER', 'DECREE'. Use null if unclear."
    )
    JUDGEMENT_DATE: Optional[str] = Field(
        default=None,
        description=(
            "Date of the judgment/order in STRICTLY DD-MM-YYYY format using hyphens only. "
            "E.g. '08-07-2025'. Do NOT use dots, slashes, or any other separator."
        )
    )
    ACTS: Optional[list[ActReference]] = Field(
        default_factory=list,
        description=(
            "Extract all legislative Acts, Codes, Rules, Regulations, and official Instructions. "
            "Procedural labels (like 'Writ Petition') are NOT acts."
        )
    )
    SUMMARY: Optional[str] = Field(
        default=None,
        description=(
            "A concise summary of the case in EXACTLY 2-3 sentences. "
            "Cover: (1) what the petitioner sought, (2) the core legal question, (3) the court's finding."
        )
    )
    RESULT: Optional[str] = Field(
        default=None,
        description="Final outcome in one word or short phrase: 'Allowed', 'Dismissed', 'Disposed', 'Remanded', 'Pending', 'Partly Allowed'."
    )


    @field_validator('BENCH', mode='after')
    @classmethod
    def format_bench_title_case(cls, v: Optional[str]) -> Optional[str]:
        if isinstance(v, str):
            # Special case to handle 'Division Bench' etc.
            return v.title()
        return v

    @field_validator('*', mode='before')
    @classmethod
    def convert_empty_list_to_none(cls, v: Any) -> Any:
        if isinstance(v, list) and len(v) == 0:
            return None
        if isinstance(v, str):
            return v.strip()
        return v

# Convenience function to create schema from dictionary
def create_legal_document(data: dict) -> LegalExtraction:
    return LegalExtraction(**data)