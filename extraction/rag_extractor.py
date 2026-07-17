"""
RAG Extractor Module
Handles extraction using single-pass LangChain structured output via Gemini API.
"""
import logging
import os
import re
from typing import Dict, Any, List

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from models.legal_document import LegalExtraction

logger = logging.getLogger(__name__)


class RagExtractor:
    def __init__(self, embedding_generator, vector_store_manager, extraction_config: dict,
                 hybrid_retriever=None):
        self.embedding_generator = embedding_generator
        self.vector_store_manager = vector_store_manager
        self.hybrid_retriever = hybrid_retriever
        
        # LLM config
        self.model_name = extraction_config.get('model_name', 'gemma-4-31b-it')
        self.temperature = extraction_config.get('temperature', 0.1)
        
        # Verify API key is set
        if not os.environ.get("GEMINI_API_KEY"):
            logger.warning("GEMINI_API_KEY environment variable is not set. LangChain extraction will fail.")

    def _retrieve_chunks(self, query: str, document_id: str, n_results: int = 5) -> Dict[str, Any]:
        """
        Retrieve relevant chunks using hybrid retriever (if available) or vector-only fallback.
        """
        if self.hybrid_retriever is not None:
            return self.hybrid_retriever.query(
                document_id=document_id,
                query_text=query,
                n_results=n_results
            )
        else:
            query_embedding = self.embedding_generator.generate_embedding(query)
            return self.vector_store_manager.query_document(
                document_id=document_id,
                query_text=query,
                n_results=n_results,
                query_embedding=query_embedding
            )

    def _gather_document_context(self, document_id: str, num_pages: int = None) -> List[str]:
        """
        Gather a comprehensive set of chunks to feed into the single-pass extraction.
        Queries different aspects of the document to ensure all fields are covered.
        Always forcibly includes the very beginning and very end of the document.
        """
        queries = [
            ("Court name, judge, petitioner, respondent, lawyers, bench composition", 15),
            ("Case number, judgement date, neutral citation, type of case", 15),
            ("Pronounced on, Delivered on, Date of Judgment, signed by, Reserved on", 10),
            ("Legal precedents, citations, acts and legislation referenced", 100),
            ("Final result, outcome, and summary of the case", 20)
        ]
        
        all_chunks = []
        
        # 1. Grab all chunks and metadata
        all_data = self.vector_store_manager.get_all_chunks(document_id)
        chunks = all_data.get('chunks', [])
        metadatas = all_data.get('metadatas', [])
        
        # If the document is small (<= 3 pages), use ALL chunks to guarantee no context is missed
        if chunks and num_pages is not None and num_pages <= 3:
            logger.info(f"Document has {num_pages} pages. Feeding entirely to LLM.")
            chunk_with_idx = [(c, m.get('chunk_index', 0)) for c, m in zip(chunks, metadatas)]
            chunk_with_idx.sort(key=lambda x: x[1])
            all_chunks = [c for c, idx in chunk_with_idx]
            return all_chunks
            
        all_chunks_with_idx = []
        
        if chunks and metadatas:
            chunk_with_idx = [(c, m.get('chunk_index', 0)) for c, m in zip(chunks, metadatas)]
            chunk_with_idx.sort(key=lambda x: x[1])
            
            # First 5 chunks (Title, Lawyers, Case Num) and Last 5 chunks (Signatures, Date)
            first_chunks = chunk_with_idx[:5]
            last_chunks = chunk_with_idx[-5:]
            all_chunks_with_idx.extend(first_chunks)
        
        # 2. Add semantically retrieved chunks for the body
        for q, limit in queries:
            results = self._retrieve_chunks(q, document_id, n_results=limit)
            if results and results.get('documents') and results['documents'][0]:
                docs = results['documents'][0]
                metas = results.get('metadatas', [[]])[0]
                if not metas:  # Fallback if metadatas is missing
                    metas = [{'chunk_index': 0} for _ in docs]
                for doc, meta in zip(docs, metas):
                    all_chunks_with_idx.append((doc, meta.get('chunk_index', 0)))
                
        # 3. Append the last chunks
        if chunks and metadatas:
            all_chunks_with_idx.extend(last_chunks)
                
        # Deduplicate chunks while preserving order of relevance
        seen = set()
        unique_chunks_with_idx = []
        for chunk, idx in all_chunks_with_idx:
            if chunk not in seen:
                seen.add(chunk)
                unique_chunks_with_idx.append((chunk, idx))
                
        # Limit to top 300 unique chunks by relevance
        unique_chunks_with_idx = unique_chunks_with_idx[:300]
        
        # We do NOT sort chronologically here!
        # Semantic search naturally groups the most relevant chunks together at the top of the list.
        # This creates a highly dense "batch" of citations for the LLM.
        # If we sort chronologically, the citations get diluted with facts/summaries, causing Gemini Flash-Lite to skip them.
        unique_chunks = [c for c, idx in unique_chunks_with_idx]
        
        logger.info(f"Gathered {len(unique_chunks)} relevance-sorted chunks for single-pass extraction")
        return unique_chunks

    def initial_extract(self, document_id: str, uploaded_file: Any = None, is_short_document: bool = False, num_pages: int = None) -> Dict[str, Any]:
        """
        Perform a hybrid extraction:
        - If uploaded_file is provided, extract Global Context visually directly from the PDF.
        - Otherwise, fallback to text-based RAG for Global Context.
        - Always use text-based RAG for Citations and Acts.
        """
        logger.info(f"Starting single-pass structured extraction for document {document_id}")
        
        context_chunks = self._gather_document_context(document_id, num_pages=num_pages)
        full_context_str = "\n\n---\n\n".join(context_chunks)
        
        from models.legal_document import GlobalContextSchema, CitationSchema, LegalExtraction
        import json
        
        try:
            # Initialize LangChain Gemini model (for Text RAG)
            llm = ChatGoogleGenerativeAI(
                model=self.model_name,
                temperature=self.temperature,
                max_retries=2
            )
            
            # PASS 1: Global Context
            if uploaded_file:
                logger.info("Running Pass 1: Global Context (Visual via Gemini API)...")
                from google import genai
                from google.genai import types
                
                client = genai.Client()
                if is_short_document:
                    logger.info("Short document detected. Running single-pass extraction (Visual via Gemini API)...")
                    schema = LegalExtraction
                    visual_prompt = (
                        "You are an expert Indian legal assistant. Extract ALL fields from the provided "
                        "legal document. Follow these rules STRICTLY and in order:\n\n"
                        "## 1. Person Names (JUDGE, PETITIONER, RESPONDENT, LAWYER_PETITIONER, LAWYER_RESPONDENT)\n"
                        "- Strip ALL honorifics, titles, and abbreviations without exception.\n"
                        "- Strip titles like 'HONOURABLE', 'MR.', 'JUSTICE', 'J.', 'C.J.', 'Dr.', 'Shri'.\n"
                        "- Strip military ranks and service numbers preceding names.\n"
                        "- Fix internal spacing around dots in initials.\n"
                        "- Output ONLY the clean person name. No title, rank, number, or punctuation prefix/suffix. However, DO NOT strip '& Ors.', 'and Ors.', or 'and Another' from PETITIONER or RESPONDENT names.\n\n"
                        "## 2. COURT\n"
                        "- Output as a SINGLE STRING, not a list.\n"
                        "- If a bench location is mentioned separately, combine it.\n\n"
                        "## 3. BENCH\n"
                        "- Look for explicit bench-type labels. E.g. 'Principal Bench', 'Division Bench'.\n"
                        "- Do NOT guess. 'Principal Bench' takes precedence if explicitly stated.\n\n"
                        "## 4. JUDGEMENT_DATE\n"
                        "- Output in DD-MM-YYYY format using hyphens ONLY.\n"
                        "- PRIORITY: Check the END of the document near signatures for 'Pronounced on', 'Delivered on', or 'Dated'.\n"
                        "- DO NOT use 'Reserved on' dates. Never use dots.\n\n"
                        "## 5. NEUTRAL_CITATION\n"
                        "- Output as a single string. Output null if not found.\n"
                        "- This can be a standard neutral citation (e.g., '2024 INSC 874') OR a unique registry header code (e.g., 'R/SCR.A/14811/2025' or similar slash-separated registry strings).\n\n"
                        "## 6. SUMMARY & RESULT\n"
                        "- Write EXACTLY 2-3 sentences for SUMMARY.\n"
                        "- Sentence 1: What the petitioner sought.\n"
                        "- Sentence 2: The core legal question or dispute.\n"
                        "- Sentence 3: The court's finding or holding.\n"
                        "- RESULT must be one or two words (e.g. 'ALLOWED', 'DISMISSED').\n\n"
                        "## 7. PRECEDENTS (Cited Cases)\n"
                        "- CRITICAL: You MUST exhaustively extract EVERY SINGLE precedent mentioned in the text.\n"
                        "- Extract every previously decided case cited as legal authority.\n\n"
                        "### 7a. Citation Type Classification\n"
                        "- Set citation_type to 'FORMAL' when you find a proper law report reference:\n"
                        "  SCC, AIR, INSC, SCC OnLine, SCR, S.C.R., S.C.C., A.C., ITD, CompCas, Cri LJ, ACJ, AWC, TNMAC, CDJ, etc.\n"
                        "  Examples: '2024 INSC 874', 'AIR 1990 SC 273', '[1967] 2 S.C.R. 762', 'CDJ 2012 MHC 6525'\n"
                        "- IMPORTANT: Keep ALL citations regardless of origin (Indian, UK, US, etc.). Do NOT set citation to null because the reporter is foreign.\n"
                        "- Set citation_type to 'FILING_NUMBER' when only a case/appeal number is available.\n"
                        "Filing numbers — store in 'case_no', NOT 'citation':\n"
                        "  Supreme Court:  'Civil Appeal No. 2634 of 2013'\n"
                        "  High Courts:    'Writ Petition No. 7594 of 2025'\n"
                        "  MANU IDs:       'MANU/PR/0119/1936' — store in case_no ONLY if directly adjacent to the case name.\n"
                        "RULE: If it has 'No.' (optional) + digits + 'of YYYY' or 'No./YYYY' (e.g., OA 1718/2023) → it is a FILING_NUMBER.\n"
                        "      If it has a reporter abbreviation (SCC, AIR, INSC, SCR, S.C.R., A.C., CDJ) → it is FORMAL.\n\n"
                        "### 7b. case_name Rules\n"
                        "- Extract the EXACT case name verbatim as it appears in the text. Do NOT change 'vs.' to 'v.' or remove titles like 'Dr.', 'and others', '& Ors.', etc.\n"
                        "- If a case is referred to as '(supra)', resolve to full case name if available elsewhere.\n"
                        "- Note: Precedent names in the text might have footnote numbers attached (e.g. 'Tamil Nadu3'). Ignore the number when extracting the case name, but ensure you still extract its full cites_paragraph.\n\n"
                        "### 7c. cites_paragraph\n"
                        "- If the text contains a block quote from the precedent, extract ONLY the quoted text itself.\n"
                        "- CRITICAL: A case is often discussed in multiple paragraphs (e.g., formally introduced in paragraph 14, and referred to as '(Supra)' in paragraph 28). You MUST extract and concatenate EVERY SINGLE PARAGRAPH where the case is discussed, separated by '\\n\\n[...] '.\n"
                        "- To find all relevant paragraphs, ALWAYS search for the formal citation first. If the citation is missing, search using the case name.\n"
                        "- A case cited parenthetically within a substantive paragraph IS a substantive mention — extract the full paragraph.\n"
                        "- If multiple cases are cited or discussed in the exact same paragraph, you MUST extract that same full paragraph for ALL of those cases. Do not leave cites_paragraph null just because it was used for another case.\n"
                        "- Set cites_paragraph to null ONLY if the citation appears in a bare numbered/bulleted list with no surrounding argument.\n"
                        "- CRITICAL: Do NOT summarise, paraphrase, or truncate.\n\n"
                        "## 8. ACTS (and Rules/Regulations/Codes)\n"
                        "- EXHAUSTIVELY extract ALL legislative Acts, Codes (e.g. Cr.P.C, IPC), Rules, Regulations.\n"
                        "- Procedural labels like 'Writ Petition' or 'Original Application' are NOT acts.\n"
                        "- Do NOT extract the 'Constitution of India' or foreign constitutions as an act, UNLESS it is a specific Constitutional Amendment Act.\n"
                        "- Output each as an object with 'act' and 'sections'.\n\n"
                        "## 9. General\n"
                        "- If a string field has no information, use null. If a list field has no information, use [].\n"
                        "- Do NOT invent or infer information not present in the document."
                    )
                else:
                    logger.info("Running Pass 1: Global Context (Visual via Gemini API)...")
                    schema = GlobalContextSchema
                    visual_prompt = (
                        "You are an expert Indian legal assistant. Extract global context fields from the provided "
                        "legal document. Follow these rules STRICTLY and in order:\n\n"
                        "## 1. Person Names (JUDGE, PETITIONER, RESPONDENT, LAWYER_PETITIONER, LAWYER_RESPONDENT)\n"
                        "- Strip ALL honorifics, titles, and abbreviations without exception.\n"
                        "- Strip titles like 'HONOURABLE', 'MR.', 'JUSTICE', 'J.', 'C.J.', 'Dr.', 'Shri'.\n"
                        "- Output ONLY the clean person name. No title, rank, number, or punctuation prefix/suffix. However, DO NOT strip '& Ors.', 'and Ors.', or 'and Another' from PETITIONER or RESPONDENT names.\n\n"
                        "## 2. COURT\n"
                        "- Output as a SINGLE STRING, not a list.\n"
                        "- If a bench location is mentioned separately, combine it.\n\n"
                        "## 3. BENCH\n"
                        "- Look for explicit bench-type labels. E.g. 'Principal Bench', 'Division Bench'.\n"
                        "- Do NOT guess. 'Principal Bench' takes precedence if explicitly stated.\n\n"
                        "## 4. JUDGEMENT_DATE\n"
                        "- Output in DD-MM-YYYY format using hyphens ONLY.\n"
                        "- PRIORITY: Check the END of the document near signatures for 'Pronounced on', 'Delivered on', or 'Dated'.\n"
                        "- DO NOT use 'Reserved on' dates. Example: '03-07-2024'. Never use dots (03.07.2024).\n\n"
                        "## 5. NEUTRAL_CITATION\n"
                        "- Output as a single string. Output null if not found.\n"
                        "- This can be a standard neutral citation (e.g., '2024 INSC 874') OR a unique registry header code (e.g., 'R/SCR.A/14811/2025' or similar slash-separated registry strings).\n\n"
                        "## 6. SUMMARY & RESULT\n"
                        "- Write EXACTLY 2-3 sentences for SUMMARY.\n"
                        "- Sentence 1: What the petitioner sought.\n"
                        "- Sentence 2: The core legal question or dispute.\n"
                        "- Sentence 3: The court's finding or holding.\n"
                        "- RESULT must be one or two words (e.g. 'ALLOWED', 'DISMISSED').\n\n"
                        "## 7. General\n"
                        "- If a string field has no information in the text, use null.\n"
                        "- If a list field has no information in the text, use [] (empty list).\n"
                        "- Do NOT invent or infer information not present in the document."
                    )
                
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=[
                        types.Part.from_uri(file_uri=uploaded_file.uri, mime_type="application/pdf"),
                        visual_prompt
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=self.temperature
                    )
                )
                global_res_dict = json.loads(response.text)
                
                if is_short_document:
                    logger.info("Short document extraction completed visually. Returning full output directly.")
                    
                    # Apply Programmatic BENCH Determination for short documents
                    judges = global_res_dict.get("JUDGE") or []
                    if not global_res_dict.get("BENCH"):
                        if len(judges) == 1:
                            global_res_dict["BENCH"] = "Single Bench"
                        elif len(judges) == 2:
                            global_res_dict["BENCH"] = "Division Bench"
                        elif 3 <= len(judges) <= 5:
                            global_res_dict["BENCH"] = "Full Bench"
                    
                    if len(judges) > 5:
                        global_res_dict["BENCH"] = "Full Bench"
                        
                    return LegalExtraction(**global_res_dict).model_dump()
                    
                global_res = GlobalContextSchema(**global_res_dict)
            else:
                logger.info("Running Pass 1: Global Context (Text RAG)...")
                global_llm = llm.with_structured_output(GlobalContextSchema)
                global_prompt = ChatPromptTemplate.from_messages([
                    ("system",
                     "You are an expert Indian legal assistant. Extract global context fields from the provided "
                     "legal document chunks. Follow these rules STRICTLY and in order:\n\n"
    
                     "## 1. Person Names (JUDGE, PETITIONER, RESPONDENT, LAWYER_PETITIONER, LAWYER_RESPONDENT)\n"
                     "- Strip ALL honorifics, titles, and abbreviations without exception:\n"
                     "  Mr., Ms., Mrs., Smt., Shri, Dr., Hon'ble, Honourable, Justice, J., JJ.,\n"
                     "  Sr., Junior, Adv., Advocate, Senior Advocate, Senior Counsel, Gp Capt, Col., etc.\n"
                     "- Strip military ranks and service numbers preceding names.\n"
                     "  Example: '15427764 H Hav Ravinder Kumar' -> 'Ravinder Kumar'\n"
                     "- Fix internal spacing around dots in initials.\n"
                     "  Example: 'Krishna P . Rodge' -> 'Krishna P Rodge', 'Y . G. Khobragade' -> 'Y G Khobragade'\n"
                     "- Output ONLY the clean person name. No title, rank, number, or punctuation prefix/suffix. However, DO NOT strip '& Ors.', 'and Ors.', or 'and Another' from PETITIONER or RESPONDENT names.\n\n"
    
                     "## 2. COURT\n"
                     "- Output as a SINGLE STRING, not a list.\n"
                     "- If a bench location is mentioned separately (e.g. 'Bench at Aurangabad'), combine it:\n"
                     "  'HIGH COURT OF JUDICATURE AT BOMBAY, BENCH AT AURANGABAD'\n\n"
                     
                     "## 3. BENCH\n"
                     "- Look for explicit bench-type labels. E.g. 'Principal Bench', 'Division Bench', 'Single Bench', 'Full Bench'.\n"
                     "- Do NOT guess. 'Principal Bench' takes precedence if explicitly stated.\n"
                     "- If only 'DB' is mentioned as a bench label, map it to 'Division Bench'.\n\n"
                     
                     "## 4. JUDGEMENT_DATE\n"
                     "- Output in DD-MM-YYYY format using hyphens ONLY.\n"
                     "- PRIORITY: Check the END of the document near signatures for 'Pronounced on', 'Delivered on', or 'Dated'.\n"
                     "- DO NOT use 'Reserved on' dates. Example: '03-07-2024'. Never use dots (03.07.2024).\n\n"
                     
                     "## 5. NEUTRAL_CITATION\n"
                     "- The neutral citation is a court-assigned unique identifier. It is NOT the case number.\n"
                     "- It appears in the document header, near the case number block, or on page 1.\n"
                     "- It follows a strict colon-separated format: YYYY:[COURT_CODE]:[SERIAL]-[BENCH_TYPE]\n"
                     "- Valid examples: '2025:BHC-AUG:17501-DB', '2024 INSC 874', '2024:DHC:4521'\n"
                     "- INVALID — do NOT confuse these with neutral citations:\n"
                     "  'WRIT PETITION NO. 7594 OF 2025'  <- this is a CASE_NUMBER\n"
                     "  'Civil Appeal No. 2634 of 2013'   <- this is a FILING_NUMBER\n"
                     "- Output as a single string. Output null if not found — NOT [] or ''.\n\n"
                     
                     "## 6. SUMMARY & RESULT\n"
                     "- Write EXACTLY 2-3 sentences for SUMMARY.\n"
                     "- Sentence 1: What the petitioner sought.\n"
                     "- Sentence 2: The core legal question or dispute.\n"
                     "- Sentence 3: The court's finding or holding.\n"
                     "- RESULT must be one or two words (e.g. 'ALLOWED', 'DISMISSED').\n\n"
    
                     "## 7. General\n"
                     "- If a string field has no information in the text, use null.\n"
                     "- If a list field has no information in the text, use [] (empty list).\n"
                     "- Do NOT invent or infer information not present in the document.\n"
                     "- Do NOT output any fields not defined in the schema."),
                    ("human", "Document Context:\n{context}\n\nExtract the global context data.")
                ])
                global_chain = global_prompt | global_llm
                logger.info("Calling Gemini API for Global Context...")
                global_res = global_chain.invoke({"context": full_context_str})

            # PASS 2: Citations and Acts
            logger.info("Running Pass 2: Citations and Acts...")
            cit_llm = llm.with_structured_output(CitationSchema)
            cit_prompt = ChatPromptTemplate.from_messages([
                ("system",
                 "You are an expert Indian legal assistant. Extract PRECEDENTS and ACTS from the provided "
                 "legal document chunks. Follow these rules STRICTLY and in order:\n\n"

                 "## 1. PRECEDENTS (Cited Cases)\n"
                 "- CRITICAL: You MUST exhaustively extract EVERY SINGLE precedent mentioned in the text. DO NOT TRUNCATE the list.\n"
                 "- Extract every previously decided case cited as legal authority.\n"
                 "- If a case is referred to as '(Supra)', search the full text for its citation or filing number.\n"
                 "- Do NOT include the current document's own case number as a precedent.\n\n"

                 "## 1a. Citation Type Classification\n"
                 "- Set citation_type to 'FORMAL' when you find a proper law report reference:\n"
                 "  SCC, AIR, INSC, SCC OnLine, SCR, S.C.R., S.C.C., A.C., ITD, CompCas, Cri LJ, ACJ, AWC, TNMAC, CDJ, etc.\n"
                 "  Examples: '2019 SCC OnLine Del 10873', '2024 INSC 874', 'AIR 1990 SC 273', '[1967] 2 S.C.R. 762', 'CDJ 2012 MHC 6525'\n"
                 "- IMPORTANT: Keep ALL citations regardless of origin (Indian, UK, US, Australian, etc.). Do NOT set citation to null because the reporter is foreign.\n"
                 "- Set citation_type to 'FILING_NUMBER' when only a case/appeal/writ number is available:\n"
                 "  Examples: 'Civil Appeal No. 2634 of 2013', 'Writ Petition (L) No. 17486 of 2025'\n"
                 "- Set citation to null ONLY if no citation or filing number exists at all.\n\n"
                 
                 "## 1b. Filing Number Recognition & MANU IDs\n"
                 "Filing numbers and digital IDs follow these patterns — store in 'case_no', NOT 'citation':\n"
                 "  Supreme Court:  'Civil Appeal No. 2634 of 2013'\n"
                 "  High Courts:    'Writ Petition No. 7594 of 2025'\n"
                 "  Manupatra IDs:  'MANU/PR/0119/1936' or 'MANU/SC/0118/1961'\n"
                 "RULE: If it has 'No.' (optional) + digits + 'of YYYY' or 'No./YYYY' (e.g., OA 1718/2023) → it is a FILING_NUMBER.\n"
                 "      If it is a MANU ID → store it in case_no, BUT ONLY if the MANU ID appears directly adjacent to that specific case name in the same sentence. Do NOT assign a MANU ID from one case to a different case.\n"
                 "      If it has a reporter abbreviation (SCC, AIR, INSC, SCR, S.C.R., A.C., CDJ) → it is FORMAL.\n\n"

                 "## 1c. case_name Rules\n"
                 "- Extract the EXACT case name verbatim as it appears in the text. Do NOT change 'vs.' to 'v.' or remove titles like 'Dr.', 'and others', '& Ors.', etc.\n"
                 "- CRITICAL RULE FOR SUPRA: If a case is referred to as '(supra)' (e.g. 'SK. Nazneen (supra)'), you MUST resolve it and extract its FULL case name (e.g. 'SK. Nazneen v. State of Telangana') if the full name appears elsewhere in the context.\n"
                 "- Note: Precedent names in the text might have footnote numbers attached (e.g. 'Tamil Nadu3'). Ignore the number when extracting the case name, but ensure you still extract its full cites_paragraph.\n"
                 "  Example: 'Dr.T.V.Josh vs. Chacko P.M. and others' MUST remain exactly 'Dr.T.V.Josh vs. Chacko P.M. and others'.\n\n"
                 
                 "## 1d. cites_paragraph\n"
                 "- If the text contains a block quote from the precedent, extract ONLY the quoted text itself. Do NOT include the introductory sentence or any surrounding discussion from the current case.\n"
                 "- CRITICAL: A case is often discussed in multiple paragraphs (e.g., formally introduced in paragraph 14, and referred to as '(Supra)' in paragraph 28). You MUST extract and concatenate EVERY SINGLE PARAGRAPH where the case is discussed, separated by '\\n\\n[...] '.\n"
                 "- To find all relevant paragraphs, ALWAYS search for the formal citation first. If the citation is missing, search using the case name.\n"
                 "- A case cited parenthetically within a substantive paragraph (e.g., 'as recorded in Criminal Miscellaneous No. 3536 of 2024 (Naushad Ansari Vs. The State of Bihar)') IS a substantive mention — extract the full paragraph.\n"
                 "- If multiple cases are cited or discussed in the exact same paragraph, you MUST extract that same full paragraph for ALL of those cases. Do not leave cites_paragraph null just because it was used for another case.\n"
                 "- Set cites_paragraph to null ONLY if the citation appears in a bare numbered/bulleted list with no surrounding argument or discussion (e.g., '1. Case A reported in...; 2. Case B reported in...').\n"
                 "- CRITICAL: If meaningful, do NOT summarise, paraphrase, or truncate. You MUST include all quoted text exactly as it appears.\n\n"
                 
                 "## 2. ACTS (and Rules/Regulations/Codes)\n"
                 "- EXHAUSTIVELY extract ALL legislative Acts, Codes (e.g. Cr.P.C, IPC), Rules (e.g. Army Rules, CCA Rules), Regulations, and official Instructions directly cited.\n"
                 "- Procedural labels like 'Writ Petition' or 'Original Application' are NOT acts.\n"
                 "- Do NOT extract the 'Constitution of India' or foreign constitutions (e.g. 'Ceylon Constitution') as an act. Ignore them completely UNLESS it is a specific Constitutional Amendment Act.\n"
                 "- If extracting an amendment act, extract the FULL name. E.g. 'Constitution (25th Amendment) Act', do NOT just write '25th Amendment'.\n"
                 "- Output each as an object with 'act' (e.g. 'Army Rules', 'Constitution (25th Amendment) Act') and 'sections' (e.g. ['AR-22', 'Rule 180'], ['3']).\n\n"
                 
                 "## 3. Parties & Personnel (Batch Pass)\n"
                 "- Extract ANY names found in this chunk for: PETITIONER, RESPONDENT, LAWYER_PETITIONER, LAWYER_RESPONDENT, and JUDGE.\n"
                 "- Strip ALL honorifics, titles, and suffixes (e.g. 'HONOURABLE', 'MR.', 'JUSTICE', 'J.', 'C.J.', 'Dr.'). Output ONLY the clean person name. However, DO NOT strip '& Ors.', 'and Ors.', or 'and Another' from PETITIONER or RESPONDENT names.\n"
                 "- These will be aggregated with the global context pass. Ensure you capture names even if they appear in the middle of the document.\n\n"
                 
                 "## 4. General\n"
                 "- If a list field has no information in the text, use [] (empty list).\n"
                 "- Do NOT invent or infer information not present in the document."),
                ("human", "Document Context:\n{context}\n\nExtract the precedents and acts.")
            ])
            cit_chain = cit_prompt | cit_llm
            logger.info("Calling Gemini API for Citations and Acts in batches...")
            
            merged_precedents = []
            merged_acts = []
            merged_parties = {
                "PETITIONER": [], "RESPONDENT": [], "JUDGE": [],
                "LAWYER_PETITIONER": [], "LAWYER_RESPONDENT": []
            }
            
            batch_size = 50
            for i in range(0, len(context_chunks), batch_size):
                batch = context_chunks[i:i+batch_size]
                batch_context = "\n\n---\n\n".join(batch)
                
                logger.info(f"Processing Pass 2 batch {i//batch_size + 1} of {(len(context_chunks)-1)//batch_size + 1}...")
                cit_res: CitationSchema = cit_chain.invoke({"context": batch_context})
                
                if cit_res.PRECEDENTS:
                    merged_precedents.extend(cit_res.PRECEDENTS)
                if cit_res.ACTS:
                    merged_acts.extend(cit_res.ACTS)
                if cit_res.PETITIONER:
                    merged_parties["PETITIONER"].extend(cit_res.PETITIONER)
                if cit_res.RESPONDENT:
                    merged_parties["RESPONDENT"].extend(cit_res.RESPONDENT)
                if cit_res.JUDGE:
                    merged_parties["JUDGE"].extend(cit_res.JUDGE)
                if cit_res.LAWYER_PETITIONER:
                    merged_parties["LAWYER_PETITIONER"].extend(cit_res.LAWYER_PETITIONER)
                if cit_res.LAWYER_RESPONDENT:
                    merged_parties["LAWYER_RESPONDENT"].extend(cit_res.LAWYER_RESPONDENT)
                
                # Sleep to respect Gemini Free Tier 15 RPM rate limits
                import time
                time.sleep(5)
                    
            # Deduplicate precedents using normalized case_name as the primary key
            # When duplicates are found, merge by keeping the richest data
            def normalize_case_key(name):
                if not name: return ''
                n = name.strip().lower()
                # Remove common suffixes/variations for matching
                n = re.sub(r'\s*\(supra\)', '', n)
                n = re.sub(r'\s*&\s*ors\.?', '', n)
                n = re.sub(r'\s*and\s+ors\.?', '', n)
                n = re.sub(r'\s*and\s+others?', '', n)
                n = re.sub(r'\s*and\s+anr\.?', '', n)
                # Normalize separators: vs., v., versus → v
                n = re.sub(r'\s+(vs\.?|versus)\s+', ' v ', n)
                # Strip all punctuation and extra spaces for fuzzy matching
                n = re.sub(r'[^\w\s]', '', n)
                n = re.sub(r'\s+', ' ', n).strip()
                return n
            
            precedent_map = {}  # normalized_name -> Precedent object
            for p in merged_precedents:
                key = normalize_case_key(p.case_name)
                if not key:
                    continue
                    
                if key not in precedent_map:
                    precedent_map[key] = p
                else:
                    existing = precedent_map[key]
                    # Merge: keep non-null citation
                    if not existing.citation and p.citation:
                        existing.citation = p.citation
                    # Merge: keep non-null case_no
                    if not existing.case_no and p.case_no:
                        existing.case_no = p.case_no
                    # Merge cites_paragraph: concatenate instead of overwrite to preserve all contexts
                    if p.cites_paragraph:
                        if not existing.cites_paragraph:
                            existing.cites_paragraph = p.cites_paragraph
                        elif p.cites_paragraph not in existing.cites_paragraph and existing.cites_paragraph not in p.cites_paragraph:
                            is_p_supra = '(supra)' in p.cites_paragraph.lower()
                            is_ex_supra = '(supra)' in existing.cites_paragraph.lower()
                            
                            if is_ex_supra and not is_p_supra:
                                existing.cites_paragraph = p.cites_paragraph + "\n\n[...] " + existing.cites_paragraph
                            else:
                                existing.cites_paragraph = existing.cites_paragraph + "\n\n[...] " + p.cites_paragraph
                    # Keep longer case_name (more complete)
                    if p.case_name and len(p.case_name) > len(existing.case_name):
                        existing.case_name = p.case_name
                        
            unique_precedents = list(precedent_map.values())
                    
            def normalize_act_name(name):
                if not name:
                    return ""
                name = name.strip().lower()
                name = re.sub(r',?\s*\d{4}$', '', name).strip()
                
                replacements = {
                    "first": "1st", "second": "2nd", "third": "3rd", "fourth": "4th", 
                    "fifth": "5th", "sixth": "6th", "seventh": "7th", "eighth": "8th", 
                    "ninth": "9th", "tenth": "10th", "eleventh": "11th", "twelfth": "12th",
                    "thirteenth": "13th", "fourteenth": "14th", "fifteenth": "15th",
                    "sixteenth": "16th", "seventeenth": "17th", "eighteenth": "18th",
                    "nineteenth": "19th", "twentieth": "20th", "twenty-first": "21st",
                    "twenty first": "21st", "twentyfirst": "21st", "twenty-second": "22nd",
                    "twenty second": "22nd", "twentysecond": "22nd", "twenty-third": "23rd",
                    "twenty third": "23rd", "twentythird": "23rd", "twenty-fourth": "24th",
                    "twenty fourth": "24th", "twentyfourth": "24th", "twenty-fifth": "25th",
                    "twenty fifth": "25th", "twentyfifth": "25th", "twenty-sixth": "26th",
                    "twenty sixth": "26th", "twentysixth": "26th", "twenty-seventh": "27th",
                    "twenty seventh": "27th", "twentyseventh": "27th", "twenty-eighth": "28th",
                    "twenty eighth": "28th", "twentyeighth": "28th", "twenty-ninth": "29th",
                    "twenty ninth": "29th", "twentyninth": "29th", "thirtieth": "30th"
                }
                for old in sorted(replacements.keys(), key=len, reverse=True):
                    new = replacements[old]
                    name = name.replace(old, new)
                    
                if "amendment" in name and "constitution" in name:
                    name = re.sub(r'constitution\s*\(?', '', name)
                    name = name.replace(')', '').strip()
                    
                return name

            # Deduplicate and merge ACTS
            act_map = {}
            for a in merged_acts:
                act_norm = normalize_act_name(a.act)
                if not act_norm:
                    continue
                    
                if act_norm not in act_map:
                    act_map[act_norm] = a
                    if act_map[act_norm].sections is None:
                        act_map[act_norm].sections = []
                else:
                    # Update act name if the new one is longer/more descriptive
                    if a.act and len(a.act) > len(act_map[act_norm].act):
                        act_map[act_norm].act = a.act
                        
                    if a.sections:
                        existing_sections = act_map[act_norm].sections
                        if existing_sections is None:
                            existing_sections = []
                            act_map[act_norm].sections = existing_sections
                            
                        for sec in a.sections:
                            if sec not in existing_sections:
                                existing_sections.append(sec)
                                
            unique_acts = list(act_map.values())
            
            for a in unique_acts:
                if isinstance(a.sections, list) and len(a.sections) == 0:
                    a.sections = None
                    
            cit_res_dict = {
                "PRECEDENTS": [p.model_dump() for p in unique_precedents],
                "ACTS": [a.model_dump() for a in unique_acts]
            }
            
            # Merge the two passes into LegalExtraction dictionary
            extracted_data = global_res.model_dump()
            extracted_data.update(cit_res_dict)
            
            def normalize_person_name(name):
                if not name: return ''
                n = name.strip().lower()
                n = re.sub(r'^(mr|mrs|ms|dr|shri|smt|justice|hon\'?ble|sir|lord)\.?\s+', '', n).strip()
                n = re.sub(r'\s+(j|cj|cji|c\.j\.|c\.j\.i\.|j\.)\s*$', '', n).strip()
                n_dense = re.sub(r'[\s\.]+', '', n)
                return n_dense
                
            # Merge party lists from both passes uniquely using smart substring deduplication
            for key in ["PETITIONER", "RESPONDENT", "JUDGE", "LAWYER_PETITIONER", "LAWYER_RESPONDENT"]:
                combined = (extracted_data.get(key) or []) + merged_parties[key]
                unique_dict = {}
                for item in combined:
                    if not item: continue
                    norm = normalize_person_name(item)
                    if not norm: continue
                    
                    matched_key = None
                    for existing_norm in list(unique_dict.keys()):
                        # Substring match (e.g. 'grover' matches 'angrover') with length protection
                        if (norm in existing_norm or existing_norm in norm) and len(min(norm, existing_norm, key=len)) >= 4:
                            matched_key = existing_norm
                            break
                            
                    if matched_key:
                        # Keep the longer, more descriptive original name
                        if len(item) > len(unique_dict[matched_key]):
                            del unique_dict[matched_key]
                            new_key = norm if len(norm) > len(matched_key) else matched_key
                            unique_dict[new_key] = item
                    else:
                        unique_dict[norm] = item
                        
                extracted_data[key] = list(unique_dict.values()) if unique_dict else None
                
            # Programmatic BENCH Determination based on JUDGE count
            judges = extracted_data.get("JUDGE") or []
            if not extracted_data.get("BENCH"):
                if len(judges) == 1:
                    extracted_data["BENCH"] = "Single Bench"
                elif len(judges) == 2:
                    extracted_data["BENCH"] = "Division Bench"
                elif 3 <= len(judges) <= 5:
                    extracted_data["BENCH"] = "Full Bench"
            
            # If there are more than 5 judges, set the BENCH to 'Full Bench' (Override)
            if len(judges) > 5:
                extracted_data["BENCH"] = "Full Bench"
            
            logger.info("Successfully completed two-pass extraction.")
            
            # Post-process: Regex fallback for neutral citation if LLM missed it
            if not extracted_data.get("NEUTRAL_CITATION"):
                nc_patterns = [
                    r"\d{4}\s*:\s*[A-Za-z0-9-]+\s*:\s*\d+(?:\s*-\s*[A-Za-z0-9]+)?",
                    r"\d{4}\s+INSC\s+\d+"
                ]
                for pattern in nc_patterns:
                    match = re.search(pattern, full_context_str, re.IGNORECASE)
                    if match:
                        extracted_data["NEUTRAL_CITATION"] = match.group(0).strip()
                        logger.info(f"Regex fallback extracted NEUTRAL_CITATION: {match.group(0)}")
                        break
            
            # Post-process to resolve any 'Unknown' citations using targeted retrieval
            extracted_data = self._resolve_unknown_citations(extracted_data, document_id)
            
            return extracted_data
            
        except Exception as e:
            logger.error(f"Single-pass extraction failed: {e}")
            # Return empty defaults if extraction completely fails
            return {
                "COURT": None, "JUDGE": [], "PETITIONER": [], "RESPONDENT": [],
                "PRECEDENTS": [], "LAWYER_PETITIONER": [], "LAWYER_RESPONDENT": [],
                "NEUTRAL_CITATION": None, "CASE_NUMBER": [], "DOCUMENT_TYPE": None,
                "JUDGEMENT_DATE": None, "ACTS": [], "SUMMARY": "", 
                "RESULT": "", "BENCH": None
            }

    def _resolve_unknown_citations(self, extracted_data: Dict[str, Any], document_id: str) -> Dict[str, Any]:
        """
        If any precedent has an 'Unknown' citation, query the vector store using the case_name
        to find the chunk where it was originally cited and extract the formal citation.
        """
        precedents = extracted_data.get("PRECEDENTS", [])
        if not precedents:
            return extracted_data
            
        needs_resolution = [p for p in precedents if p.get("citation") == "Unknown" and p.get("case_name")]
        
        if not needs_resolution:
            return extracted_data
            
        logger.info(f"Resolving {len(needs_resolution)} unknown citations via targeted retrieval...")
        
        try:
            from pydantic import BaseModel, Field
            
            class CitationResolution(BaseModel):
                citation: str = Field(description="The formal citation or filing number. 'Unknown' if not found.")
                
            llm = ChatGoogleGenerativeAI(
                model=self.model_name,
                temperature=0.1,
                max_retries=2
            )
            structured_llm = llm.with_structured_output(CitationResolution)
            
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are an expert legal assistant. You are given excerpts from a legal document. "
                           "Find the formal legal citation or case filing number (e.g., 'Writ Petition No...', 'OA 123/2020') "
                           "for the case named '{case_name}'. Extract ONLY the pure citation. If it is not present in the context, output 'Unknown'."),
                ("human", "Context:\n{context}")
            ])
            
            chain = prompt | structured_llm
            
            for p in needs_resolution:
                case_name = p["case_name"]
                # Query the vector store specifically for this case name
                results = self._retrieve_chunks(case_name, document_id, n_results=10)
                if results and results.get('documents') and results['documents'][0]:
                    context = "\n\n---\n\n".join(results['documents'][0])
                    res = chain.invoke({"case_name": case_name, "context": context})
                    if res and res.citation and res.citation != "Unknown":
                        logger.info(f"Resolved citation for {case_name}: {res.citation}")
                        p["citation"] = res.citation
                        
        except Exception as e:
            logger.error(f"Failed to resolve unknown citations: {e}")
            
        return extracted_data

    def heal_fields(self, initial_extraction: Dict[str, Any], failed_fields: List[str], document_id: str) -> Dict[str, Any]:
        """
        With LangChain structured outputs, validation failures are extremely rare 
        since the LLM is constrained to the schema. We simply return the initial extraction.
        """
        logger.info("Self-healing skipped: Structured output guarantees schema compliance.")
        return initial_extraction
