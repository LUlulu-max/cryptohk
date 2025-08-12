from fastapi import Depends, status
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from typing import Optional
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv("config/.env")

# Initialize rate limiter
limiter = Limiter(key_func=get_remote_address)

# Initialize Redis for session management (OPTIONAL)
redis_client = None
if os.getenv("USE_REDIS", "false").lower() == "true":
    try:
        import redis
        redis_client = redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"))
        print("✅ Redis connected for rate limiting")
    except Exception as e:
        print(f"⚠️  Redis connection failed: {e}")
        redis_client = None
else:
    print("ℹ️  Redis disabled - using in-memory rate limiting")



class RateLimitConfig:
    """Rate limiting configuration."""
    
    @staticmethod
    def get_rate_limit() -> str:
        """Get rate limit string."""
        return f"{os.getenv('RATE_LIMIT_REQUESTS_PER_MINUTE', '1000')}/minute"
    
    @staticmethod
    def get_burst_limit() -> str:
        """Get burst limit string."""
        return f"{os.getenv('RATE_LIMIT_BURST', '100')}/second"


def setup_rate_limiting(app):
    """Setup rate limiting for the application."""
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
