from pydantic import BaseModel, Field


class Chunk(BaseModel):

    headline: str = Field(
        description="A short title describing the topic."
    )

    summary: str = Field(
        description="A short summary of the original text."
    )

    original_text: str = Field(
        description="Original text belonging to this semantic chunk."
    )


class Chunks(BaseModel):

    chunks: list[Chunk]