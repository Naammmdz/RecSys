def explain_metadata_evidence(movie_title: str, matched_attributes: list[str]) -> str:
    if not matched_attributes:
        return f"{movie_title} was recommended by collaborative preference signals."
    return f"{movie_title} matches your history through: {', '.join(matched_attributes)}."
