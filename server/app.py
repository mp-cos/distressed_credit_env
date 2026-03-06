"""FastAPI application for the distressed credit environment server.

Serves both the OpenEnv HTTP/WebSocket API and the web interface at /web.
"""

import os

os.environ["ENABLE_WEB_INTERFACE"] = "true"

from openenv.core.env_server import create_app

from distressed_credit_env.models import NegotiationAction, NegotiationObservation

from .environment import DistressedCreditEnv

app = create_app(
    DistressedCreditEnv,
    NegotiationAction,
    NegotiationObservation,
    env_name="distressed-credit-env",
)
