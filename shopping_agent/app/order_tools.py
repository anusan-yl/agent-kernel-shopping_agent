from agentkernel.core import ToolContext
from app.tools import get_current_cart, find_product_by_id
from uuid import uuid4


def prepare_checkout(name: str, address: str, phone: str):
    """Prepare an order for customer confirmation"""

    session = ToolContext.get().session
    cart = get_current_cart()

    if not cart.items:
        return {"message": "Your cart is empty."}
    total = 0
    products = []

    for product_id, quantity in cart.items.items():
        product = find_product_by_id(product_id)

        if product is None or quantity > product["stock"]:
            return {"message": "Product unavailable or insufficient stock."}

        total += product["price"] * quantity
        products.append({"name": product["name"], "quantity": quantity})

    order = {
        "name": name,
        "address": address,
        "phone": phone,
        "products": products,
        "total": total,
        "cart_items": cart.items.copy(),
    }

    session.set("pending_order", order)

    return {"message": "Please confirm your order.", "order": order}


def confirm_checkout() -> dict:
    """Create a demo order after confirmation."""

    session = ToolContext.get().session
    order = session.get("pending_order")

    if order is None:
        return {"message": "Prepare checkout first."}

    cart = get_current_cart()

    if cart.items != order["cart_items"]:
        session.delete("pending_order")
        return {"message": "Cart changed. Prepare checkout again."}

    for product_id, quantity in cart.items.items():
        product = find_product_by_id(product_id)

        if product is None or quantity > product["stock"]:
            return {"message": "Insufficient stock."}

    order["order_id"] = str(uuid4())[:8]
    order["status"] = "Demo order created"

    session.set("last_order", order)
    session.delete("pending_order")

    cart.clear()

    return {
        "message": "Demo order created successfully.",
        "order_id": order["order_id"],
        "total": order["total"],
    }
