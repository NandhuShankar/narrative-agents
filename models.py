from pydantic import BaseModel, Field
from typing import Optional

class CharacterProfile(BaseModel):
    personality:   str
    values:        str
    arc:           str
    relationships: str

class NarrativeArc(BaseModel):
    major_beats:        list[str]
    unresolved_threads: list[str]
    current_tension:    str

class StoryMemory(BaseModel):
    characters:    dict[str, CharacterProfile]
    world_rules:   list[str]
    narrative_arc: NarrativeArc

class AgentIssue(BaseModel):
    description: str
    evidence:    str
    suggestion:  str

class AgentOutput(BaseModel):
    verdict:    str
    severity:   int = Field(ge=0, le=3)
    confidence: float = Field(ge=0.0, le=1.0)
    issues:     list[AgentIssue]
    assessment: str

class TokenStats(BaseModel):
    total_input:  int = 0
    total_output: int = 0
    total_calls:  int = 0
    stage_times:  dict[str, float] = {}

class PipelineState(BaseModel):
    story_corpus:  str
    new_idea:      str
    corpus_id:     Optional[str]            = None
    memory:        Optional[dict]           = None
    characters:    Optional[list[str]]      = None
    retrieved:     Optional[dict]           = None
    scan_results:  Optional[dict]           = None
    story_metrics: Optional[dict]           = None
    round1:        Optional[dict]           = None
    consensus:     Optional[dict]           = None
    compressed:    Optional[str]            = None
    round2:        Optional[dict]           = None
    final_report:  Optional[str]            = None
    token_stats:   Optional[TokenStats]     = None
    reeval_count:  int                      = 0
    audit_trail:   list[dict]               = []
    error:         Optional[str]            = None