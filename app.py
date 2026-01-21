"""
FastAPI REST service for the autocorrect engine.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from main import correct_sentence, get_autocorrect_objects

# Initialize FastAPI app
app = FastAPI(
    title="Autocorrect Engine API",
    description="High-performance, lexicon-based autocorrect system using Levenshtein distance",
    version="1.0.0",
)

# Initialize autocorrect objects on startup
tree, lexicon, phonetic_index = get_autocorrect_objects()


class CorrectionRequest(BaseModel):
    """Request model for text correction."""

    text: str


class CorrectionResponse(BaseModel):
    """Response model for text correction."""

    corrected: str
    original: str


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Autocorrect Engine API",
        "version": "1.0.0",
        "endpoints": {
            "POST /correct": "Correct text using autocorrect engine",
            "GET /health": "Health check endpoint",
        },
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "lexicon_size": len(lexicon),
        "service": "autocorrect-engine",
    }


@app.post("/correct", response_model=CorrectionResponse)
async def correct_text(request: CorrectionRequest):
    """
    Correct text using the autocorrect engine.

    Args:
        request: CorrectionRequest containing the text to correct

    Returns:
        CorrectionResponse with the corrected text
    """
    try:
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")

        corrected_text = correct_sentence(request.text, tree, lexicon, phonetic_index)

        return CorrectionResponse(corrected=corrected_text, original=request.text)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing text: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
