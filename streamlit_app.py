"""Run with: python -m streamlit run streamlit_app.py"""

from pathlib import Path

from src.streamlit_ui import run


if __name__ == "__main__":
    run(Path(__file__).resolve().parent)
