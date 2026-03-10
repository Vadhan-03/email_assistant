"""
LangChain-based RAG implementation for context-aware email reply generation.
Uses sentence-transformers for embeddings and in-memory vector store.
"""

import re
from typing import Optional, List, Tuple
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration


from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

DEFAULT_MODEL = "google/flan-t5-base"

_tokenizer = None
_model = None
_vector_store = None
_embeddings = None

REFERENCE_EMAILS = [
    {
        "content": """Issue: Shipment Delay
Customer: Arun Mehta
Tracking: SHP458921
Email: The shipment with tracking ID SHP458921 was supposed to arrive yesterday but status shows In Transit. Urgent for store replenishment.
Response: Dear Arun Mehta, Thank you for reaching out about the delayed shipment SHP458921. I sincerely apologize for this inconvenience. I understand this is urgent for your store replenishment. I have escalated this to our logistics team and they are actively tracking the shipment. You will receive an update with the new delivery timeline within 4 hours. Regarding tracking ID: SHP458921. Best regards, Customer Support Team"""
    },
    {
        "content": """Issue: Damaged Goods
Customer: Ritika Sharma
Order: ORD78324
Email: We received order ORD78324 today. Two cartons were damaged and items inside are broken. Please advise on next steps for replacement.
Response: Dear Ritika Sharma, I am very sorry to hear that two cartons from order ORD78324 arrived damaged. We take such incidents seriously. Please share clear photos of the damaged cartons and broken items. Once received, we will process a replacement shipment within 24 hours and provide a return label. Regarding order: ORD78324. Best regards, Customer Support Team"""
    },
    {
        "content": """Issue: Missing Carton
Customer: Vikram Singh
Shipment: SHP77431
Email: Received shipment SHP77431 today. Invoice lists 5 cartons but only 4 were delivered. Please investigate if remaining carton is in transit.
Response: Dear Vikram Singh, Thank you for bringing this to our attention. I apologize for the missing carton from shipment SHP77431. I understand this affects your inventory. I am immediately checking with our warehouse and carrier to locate the 5th carton. It may be in transit or at a sorting facility. I will update you within 2 hours with the exact status. Regarding shipment: SHP77431. Best regards, Customer Support Team"""
    },
    {
        "content": """Issue: Delivery ETA Request
Customer: Rohit Jain
Shipment: SHP99021
Email: Could you please share latest delivery ETA for shipment SHP99021? Our customer is asking for update and we need to plan warehouse operations.
Response: Dear Rohit Jain, Thank you for your inquiry about the delivery timeline for shipment SHP99021. I understand your customer is waiting and you need to plan warehouse operations. I am checking the current status with our carrier and will provide you with the latest ETA and transit updates within the next hour. Regarding tracking ID: SHP99021. Best regards, Customer Support Team"""
    },
    {
        "content": """Issue: Proof of Delivery Request
Customer: Anjali Nair
Shipment: SHP66812
Email: We require proof of delivery for shipment SHP66812 delivered last week to Chennai warehouse. Please share signed POD at earliest.
Response: Dear Anjali Nair, We have received your request for Proof of Delivery for shipment SHP66812. I understand you need the signed POD for your records. I am retrieving the delivery confirmation and signed POD from our carrier. These documents will be shared with you via email within 4 hours. Regarding tracking ID: SHP66812. Best regards, Customer Support Team"""
    }
]

ISSUE_CATEGORIES = [
    "Shipment Delay",
    "Damaged Goods",
    "Missing Carton",
    "Delivery ETA Request",
    "Proof of Delivery Request",
]


def _get_embeddings():
    """Initialize embeddings model."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    return _embeddings


def _get_vector_store():
    """Initialize vector store with reference emails."""
    global _vector_store
    if _vector_store is None:
        documents = [Document(page_content=ref["content"]) for ref in REFERENCE_EMAILS]
        
        _vector_store = FAISS.from_documents(documents, _get_embeddings())
    return _vector_store


def _get_model_and_tokenizer(model_name: str = DEFAULT_MODEL):
    """Lazy load FLAN-T5 model and tokenizer."""
    global _tokenizer, _model
    if _model is None or _tokenizer is None:
        _tokenizer = T5Tokenizer.from_pretrained(model_name, legacy=False)
        _model = T5ForConditionalGeneration.from_pretrained(
            model_name, 
            device_map="auto" if torch.cuda.is_available() else None
        )
    return _model, _tokenizer


def _call_flan_t5(
    prompt: str, 
    model_name: str = DEFAULT_MODEL, 
    max_new_tokens: int = 256,
    temperature: float = 0.3,
    top_p: float = 0.9,
) -> str:
    """Call local FLAN-T5 model; returns generated text."""
    try:
        model, tokenizer = _get_model_and_tokenizer(model_name)
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0,
        )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response.strip()
    except Exception as e:
        raise RuntimeError(
            f"Failed to run FLAN-T5 model {model_name}. "
            f"Ensure transformers and torch are installed. Original error: {e}"
        ) from e


def _normalize_category(text: str) -> str:
    """Map free-form LLM output to one of ISSUE_CATEGORIES."""
    clean = text.strip().split("\n")[0].strip()
    clean = re.sub(r'^["\']|["\']$', "", clean)
    clean = re.sub(r"^(category|issue|type)\s*:\s*", "", clean, flags=re.I)
    for cat in ISSUE_CATEGORIES:
        if cat.lower() in clean.lower() or clean.lower() in cat.lower():
            return cat
    lower = clean.lower()
    if "delay" in lower or "delayed" in lower or "late" in lower:
        return "Shipment Delay"
    if "damag" in lower or "broken" in lower:
        return "Damaged Goods"
    if "missing" in lower or "carton" in lower and "missing" in lower:
        return "Missing Carton"
    if "eta" in lower or "timeline" in lower or "when" in lower:
        return "Delivery ETA Request"
    if "proof" in lower or "pod" in lower:
        return "Proof of Delivery Request"
    return ISSUE_CATEGORIES[0]


def classify_issue(email: str, model: str = DEFAULT_MODEL) -> str:
    """Classify the customer email into one of the support categories."""
    prompt = f"""Classify the following email into one of these categories:
- Shipment Delay
- Damaged Goods
- Missing Carton
- Delivery ETA Request
- Proof of Delivery Request

Email: {email.strip()}
Category:"""

    raw = _call_flan_t5(prompt, model_name=model, max_new_tokens=20)
    return _normalize_category(raw)


def summarize_email(email: str, model: str = DEFAULT_MODEL) -> str:
    """Generate a one or two sentence summary of the email."""
    prompt = f"Summarize the following email in one or two short sentences: {email.strip()}"

    raw = _call_flan_t5(prompt, model_name=model, max_new_tokens=60)
    summary = raw.strip().split("\n")[0]
    if len(summary) > 300:
        summary = summary[:297] + "..."
    return summary


def _extract_name(email: str, model: str = DEFAULT_MODEL) -> str:
    """Extract sender name with fallback heuristics."""
    name_prompt = f"Extract only the sender's full name from the signature. If not found, say 'Customer'. Email: {email.strip()} Name:"
    name = _call_flan_t5(name_prompt, model_name=model, max_new_tokens=20)
    
    invalid_keywords = ["support", "eta", "shipment", "subject", "request", "delivery", "tracking", "latest", "updated", "status", "coordinator", "chain", "pod", "proof", "logistics", "team"]
    is_invalid = any(word in name.lower() for word in invalid_keywords)
    
    signoffs = ["Thanks", "Regards", "Sincerely", "Best", "Cheers"]
    pattern = r"(?:{})\b[,\s]*\n+(.*)".format("|".join(signoffs))
    matches = list(re.finditer(pattern, email, re.I))
    if matches:
        potential_name = matches[-1].group(1).strip().split('\n')[0].strip()
        if 0 < len(potential_name) < 40 and len(potential_name.split()) <= 3:
            if not any(word in potential_name.lower() for word in invalid_keywords):
                if is_invalid or not name or name == "Customer" or len(name.split()) > 3:
                    name = potential_name

    if not name or "extract" in name.lower() or len(name) > 30 or any(word in name.lower() for word in invalid_keywords):
        name = "Customer"
    
    name = re.sub(r"^(the sender is|sender|name|it is)\s*:\s*", "", name, flags=re.I).strip()
    name = re.sub(r'["\']', '', name)
    
    if any(word in name.lower() for word in invalid_keywords) or len(name) < 2:
        name = "Customer"
    
    return name


def _extract_tracking_id(email: str, model: str = DEFAULT_MODEL) -> str:
    """Extract tracking/order ID."""
    id_prompt = f"Extract only the alphanumeric tracking ID or order number (like SHP12345 or ORD12345). Email: {email.strip()} ID:"
    tracking_id = _call_flan_t5(id_prompt, model_name=model, max_new_tokens=20)
    tracking_id = re.sub(r"^(pod|id|order|tracking|number)\s*[:\-\s]*", "", tracking_id, flags=re.I).strip()
    id_match = re.search(r"([A-Z0-9]{3,})", tracking_id, re.I)
    if id_match:
        tracking_id = id_match.group(1)
    else:
        tracking_id = tracking_id.split()[0] if tracking_id else ""
    return tracking_id


def generate_reply(email: str, issue_type: Optional[str] = None, model: str = DEFAULT_MODEL) -> str:
    """
    Generate a context-aware reply using RAG to retrieve relevant examples,
    then use FLAN-T5 to generate a personalized response.
    """
    vector_store = _get_vector_store()
    
    name = _extract_name(email, model)
    tracking_id = _extract_tracking_id(email, model)
    
    query = f"Issue: {issue_type}\nEmail: {email[:200]}"
    relevant_docs = vector_store.similarity_search(query, k=2)
    
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    
    rag_prompt = f"""You are a professional customer support agent. Use the following reference examples to understand the tone and style, then write a new personalized reply to the customer email.

Reference examples:
{context}

Now write a reply to this new email:
Customer Email:
{email.strip()}

Your reply should:
1. Start with "Dear {name},"
2. Acknowledge their specific concern
3. Provide reassurance and next steps
4. Mention the tracking/order ID: {tracking_id}
5. End with "Best regards, Customer Support Team"

Support Reply:"""

    generated_reply = _call_flan_t5(rag_prompt, model_name=model, max_new_tokens=200, temperature=0.3)
    generated_reply = generated_reply.strip()

    if not generated_reply.lower().startswith("dear"):
        generated_reply = f"Dear {name},\n\n{generated_reply}"
    else:
        generated_reply = re.sub(r"^Dear\s+[^,]+,\s*", f"Dear {name},\n\n", generated_reply, flags=re.I)

    closings = ["Regards", "Best regards", "Sincerely", "Best", "Cheers", "Thanks", "Support Team", "Customer Support"]
    pattern = r"\b(" + "|".join(closings) + r")\b.*$"
    generated_reply = re.sub(pattern, "", generated_reply, flags=re.I | re.DOTALL).strip()

    if tracking_id and tracking_id.lower() not in generated_reply.lower():
        if any(c.isdigit() for c in tracking_id):
            generated_reply += f"\n\nRegarding tracking/order ID: {tracking_id}"

    generated_reply += "\n\nBest regards,\nCustomer Support Team"

    return generated_reply


def check_model_available(model: str = DEFAULT_MODEL) -> Tuple[bool, str]:
    """Return (ok, message) for UI status."""
    try:
        _get_model_and_tokenizer(model)
        _get_embeddings()
        _get_vector_store()
        return True, f"FLAN-T5 + RAG ready (model: {model})."
    except Exception as e:
        return False, str(e)
