"""Download player box scores (who played, and how many minutes).

    python src/23_pull_players.py --seasons 2025 2026 2027

About 23 API calls per full season. Saved files are skipped.
"""
import importlib

pull = importlib.import_module("15_pull_cbbd")
pull.ENDPOINTS = ("games/players",)

if __name__ == "__main__":
    pull.main()
