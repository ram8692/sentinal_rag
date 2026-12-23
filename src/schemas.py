# 1. Import Pydantic tools
from pydantic import BaseModel, Field


# 2. Define the structure of one semantic chunk
class Chunk(BaseModel):

    headline: str = Field(
        description="A short title describing the topic."
    )

    summary: str = Field(
        description="A short summary of the original text."
    )

    original_text: str = Field(
        description="The exact original text copied from the source document."
    )


# 3. Define the structure containing multiple chunks
class Chunks(BaseModel):

    chunks: list[Chunk] = Field(
        description="List of semantic chunks."
    )

class SemanticGroup(BaseModel):

    headline: str

    summary: str

    paragraph_ids: list[int] = Field(
    min_length=1,
    max_length=2,
    description="Must contain 1 or 2 consecutive paragraph IDs only."
)


class SemanticGroups(BaseModel):

    groups: list[SemanticGroup]    