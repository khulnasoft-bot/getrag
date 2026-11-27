import os
from starlette.responses import JSONResponse
from config.settings import PRIMEAGENT_URL, FLOW_ID, PRIMEAGENT_PUBLIC_URL


async def get_settings(request, session_manager):
    """Get application settings"""
    try:
        # Return public settings that are safe to expose to frontend
        settings = {
            "primeagent_url": PRIMEAGENT_URL,
            "flow_id": FLOW_ID,
            "primeagent_public_url": PRIMEAGENT_PUBLIC_URL,
        }

        # Only expose edit URL when a public URL is configured
        if PRIMEAGENT_PUBLIC_URL and FLOW_ID:
            settings["primeagent_edit_url"] = (
                f"{PRIMEAGENT_PUBLIC_URL.rstrip('/')}/flow/{FLOW_ID}"
            )

        return JSONResponse(settings)

    except Exception as e:
        return JSONResponse(
            {"error": f"Failed to retrieve settings: {str(e)}"}, status_code=500
        )
