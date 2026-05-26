"""
Entry point — launches the Streamlit UI.
Run with: streamlit run main.py
"""
from config.logging_config import setup_logging
setup_logging()

from ui.app import run_app

if __name__ == "__main__":
    run_app()
