import os

import uvicorn


if __name__ == "__main__":
    in_container = os.getenv("APP_ENV") == "production"
    uvicorn.run(
        "Research_agent.backend.api.app:app",
        host="0.0.0.0" if in_container else "127.0.0.1",
        port=8002,
        reload=not in_container,
    )
