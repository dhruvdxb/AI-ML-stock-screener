from .base_broker import BaseBroker
from .mock_broker import MockBroker

__all__ = ["BaseBroker", "MockBroker", "get_broker"]


def get_broker(name: str):
    """Factory: return a broker instance by name ("mock" | "fyers" | "angelone")."""
    name = (name or "mock").lower()
    if name == "mock":
        return MockBroker()
    if name == "fyers":
        from .fyers_broker import FyersBroker
        return FyersBroker()
    if name == "angelone":
        from .angelone_broker import AngelOneBroker
        return AngelOneBroker()
    raise ValueError(f"Unknown broker: {name}")
