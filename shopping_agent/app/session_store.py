from dataclasses import dataclass, field
from app.cart import ShoppingCart


@dataclass
class CustomerSession:
    session_id: str
    cart: dict[int, int] = field(default_factory=ShoppingCart)
    selected_product_id: int | None = None


class SessionStore:
    def __init__(self):
        self.sessions: dict[str, CustomerSession] = {}

    def get_session(self, session_id: str):
        if not session_id:
            raise ValueError("Session ID cannot be empty.")
        if session_id not in self.sessions:
            self.sessions[session_id] = CustomerSession(session_id=session_id)
        return self.sessions[session_id]

    def add_to_cart(self, session_id: str, product_id: int, quantity: int = 1):
        if quantity <= 0:
            raise ValueError("Quantity must be greater than zero.")
        session = self.get_session(session_id)
        print("Session ID:", session_id)
        session.cart.add(product_id, quantity)
        return session.cart.items.copy()

    def remove_from_cart(self, product_id: int, session_id: str, quantity: int):
        session = self.get_session(session_id)
        session.cart.remove(product_id, quantity)
        session.cart.items.copy()

    def view_cart(self, session_id: str):
        session = self.get_session(session_id)
        return session.cart.items.copy()

    def clear_cart(self, session_id: str):
        session = self.get_session(session_id)
        session.cart.clear()


store = SessionStore()
