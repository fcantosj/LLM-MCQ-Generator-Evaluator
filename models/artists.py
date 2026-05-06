from enum import Enum
from pydantic import BaseModel
from typing import Optional, Dict, Any, List


class Artists(str, Enum):
    """Artists featured in the museum exhibition."""
    VELAZQUEZ = "VELAZQUEZ"
    KANDINSKY = "KANDINSKY"
    DALI = "DALI"
    KOONS = "KOONS"
    HARING = "HARING"
    MONET = "MONET"
    MURAKAMI = "MURAKAMI"
    VANGOGH = "VANGOGH"
    BANKSY = "BANKSY"
    CUSTOM = "CUSTOM"


class Question(BaseModel):
    """MCQ data model."""
    id: str
    artists: Artists
    level: str
    question: str
    answers: Optional[List[str]] = None
    correct_answer: Optional[str] = None
    timestamp: Optional[str] = None
    objective: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
