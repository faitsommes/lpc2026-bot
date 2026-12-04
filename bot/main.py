#!/usr/bin/env python3
"""Connect the strategy to the competition server.

Needs bot_client.py from Lucid's official Python starter in this folder (no
longer distributed, and the server is offline). Set API_KEY to your team key:

    API_KEY='your-team-key' python3 main.py
"""

import os

import strategy
from bot_client import BotClient

if __name__ == "__main__":
    api_key = os.environ.get("API_KEY", "")
    base_url = os.environ.get("LUCID_API_BASE_URL", "https://lpc.sh")
    if strategy.TUNED:
        print(f"Using tuned parameters from {strategy.PARAMS_FILE}.")
    try:
        BotClient(api_key, base_url).connect_and_run_bot(strategy.calculate_actions)
    except KeyboardInterrupt:
        pass
