from __future__ import annotations

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "kcw_chatbot.api:app",
        host=os.environ.get("KCW_CHATBOT_HOST", "127.0.0.1"),
        port=int(os.environ.get("KCW_CHATBOT_PORT", "8000")),
    )


if __name__ == "__main__":
    main()
