"""
CLI interface for the autocorrect engine using Click.
"""

import click
from main import correct_sentence, get_autocorrect_objects


@click.command()
@click.argument("text", nargs=-1)
@click.option("--version", is_flag=True, help="Show version and exit")
def cli(text, version):
    """
    Autocorrect text using Levenshtein distance and frequency ranking.

    Examples:
        autocorrect I liek bannana
        autocorrect "Thsi is a tset"
    """
    if version:
        click.echo("Autocorrect Engine v1.0.0")
        return

    if not text:
        click.echo("Error: Please provide text to correct")
        click.echo("Usage: autocorrect I liek bannana")
        return

    # Initialize autocorrect objects
    tree, lexicon, phonetic_index = get_autocorrect_objects()

    # Join all arguments into a single string
    input_text = " ".join(text)

    # Correct the text
    corrected_text = correct_sentence(input_text, tree, lexicon, phonetic_index)

    # Output the result
    click.echo(corrected_text)


if __name__ == "__main__":
    cli()
