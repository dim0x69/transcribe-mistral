import os
import typer
from typing import List, Optional
from mistralai import Mistral
from pathlib import Path

app = typer.Typer()

@app.command()
def transcribe(
    audio_file: Path = typer.Argument(..., help="Path to the audio file to transcribe"),
    api_key: str = typer.Option(..., "--api-key", "-k", help="Mistral API Key", envvar="MISTRAL_API_KEY"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output text file path"),
    diarize: bool = typer.Option(True, "--diarize", help="Whether to speaker-diarize the transcription"),
    timestamp_granularities: Optional[List[str]] = typer.Option(
        None, 
        "--timestamp-granularity", "-g", 
        help="Timestamp granularities: 'word' and/or 'segment'"
    ),
):
    """
    Transcribe an audio file using Mistral's voxtral-mini-latest model.
    """
    if not audio_file.exists():
        typer.echo(f"Error: Audio file '{audio_file}' not found.", err=True)
        raise typer.Exit(code=1)

    client = Mistral(api_key=api_key)

    try:
        typer.echo(f"Uploading {audio_file}...")
        with open(audio_file, "rb") as f:
            uploaded_file = client.files.upload(
                file={
                    "content": f,
                    "file_name": audio_file.name,
                },
                purpose="audio"
            )
        
        # Get a signed URL for the uploaded file
        signed_url = client.files.get_signed_url(file_id=uploaded_file.id)

        # When diarize is True, timestamp_granularities must be set to ['segment'] (or include it)
        effective_granularities = timestamp_granularities
        if diarize:
            if not effective_granularities:
                effective_granularities = ["segment"]
            elif "segment" not in effective_granularities:
                effective_granularities.append("segment")

        typer.echo("Starting transcription...")
        response = client.audio.transcriptions.complete(
            model="voxtral-mini-latest",
            file_url=signed_url.url,
            diarize=diarize,
            timestamp_granularities=effective_granularities
        )

        # Determine output path
        if output is None:
            output = audio_file.with_suffix(".txt")

        # Save the transcription
        with open(output, "w", encoding="utf-8") as out_f:
            if diarize and hasattr(response, "segments") and response.segments:
                for segment in response.segments:
                    speaker = getattr(segment, "speaker_id", "Unknown")
                    start = getattr(segment, "start", 0.0)
                    end = getattr(segment, "end", 0.0)
                    out_f.write(f"[{start:0.2f} - {end:0.2f}] {speaker}: {segment.text}\n")
            else:
                out_f.write(response.text)

        typer.echo(f"Transcription saved to: {output}")

        # Cleanup: delete the uploaded file from Mistral
        try:
            client.files.delete(file_id=uploaded_file.id)
        except Exception as cleanup_err:
            typer.echo(f"Warning: Could not delete temporary file {uploaded_file.id}: {cleanup_err}", err=True)

    except Exception as e:
        typer.echo(f"Error during transcription: {e}", err=True)
        raise typer.Exit(code=1)

if __name__ == "__main__":
    app()
