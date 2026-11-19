from app.data import PRODUCTS
from app.cart import cart


def list_products() -> list:
    """
    List all available products in the database.

    Returns:
        list: A list of product names.
    """
    if not PRODUCTS:
        return ["No products available."]

    result = []
    for product in PRODUCTS:
        result.append(
            f"Name: {product['name']},"
            f" Price: {product['price']},"
            f" Stock: {product['stock']}"
        )

    return "\n".join(result)


def search_products(category: str) -> str:
    """
    Search for products based on a query.

    Args:
        category (str): The category to search for.
    """
    result = []
    for product in PRODUCTS:
        if category.lower() in product["category"].lower():
            result.append(f"Name: {product['name']}- Price: {product['price']}")

    if not result:
        return f"No products found in category '{category}'."
    return "\n".join(result)


def get_product_details(product_name: str) -> str:
    """
    Get details of a specific product.

    Args:
        product_name (str): The name of the product to get details for.
    """
    for product in PRODUCTS:
        if product_name.lower() == product["name"].lower():
            return f"Name: {product['name']}, Price: {product['price']}, Stock: {product['stock']}, Category: {product['category']}"

    return f"Product '{product_name}' not found."


def recommend_by_budget(category: str, budget: float) -> str:
    """
    Recommend products within a specified budget.

    Args:
        category (str): The category of products to recommend.
        budget (float): The budget to filter products by.
    """
    result = []
    for product in PRODUCTS:
        if (
            product["category"].lower() == category.lower()
            and product["price"] <= budget
        ):
            result.append(f"Name: {product['name']}, Price: {product['price']}")

    if not result:
        return (
            f"No products found in category '{category}' within the budget of {budget}."
        )
    return "\n".join(result)


def get_category_list() -> str:
    """
    Get a list of unique product categories.

    Returns:
        str: A string containing the unique product categories.
    """
    categories = set(product["category"] for product in PRODUCTS)
    return ", ".join(categories)


def find_product_by_id(product_id: int) -> dict:
    """
    Find a product by its ID.

    Args:
        product_id (int): The ID of the product to find.

    Returns:
        dict: The product details if found, otherwise None.
    """
    for product in PRODUCTS:
        if product["id"] == product_id:
            return product
    return None


def add_to_cart(product_id: int, quantity: int = 1) -> str:
    """
    Add a product to the shopping cart.

    Args:
        product_id (int): The ID of the product to add.
        quantity (int): The quantity of the product to add.

    Returns:
        str: A message indicating the result of the operation.
    """
    product = find_product_by_id(product_id)
    if not product:
        return f"Product with ID {product_id} not found."

    if quantity <= 0:
        return "Quantity must be greater than zero."

    stock = product.get("stock")
    current_quantity = cart.items.get(product_id, 0)
    requested_quantity = current_quantity + quantity

    if stock is not None and requested_quantity > stock:
        return f"Cannot add {quantity} of '{product['name']}' to cart. Only {stock - current_quantity} left in stock."
    cart.add(product_id, quantity)
    return f"Added {quantity} of '{product['name']}' to cart."


def view_cart() -> str:
    """
    View the contents of the shopping cart.

    Returns:
        str: A string representation of the cart contents.
    """
    items = []
    total = 0
    for product_id, quantity in cart.items.items():
        product = find_product_by_id(product_id)
        if product:
            item_total = product["price"] * quantity
            total += item_total
            items.append(
                {
                    "product_id:": product_id,
                    "name": product["name"],
                    "quantity": quantity,
                    "price": product["price"],
                    "total": item_total,
                }
            )
    return {"items": items, "total": total}


def remove_from_cart(product_id: int, quantity: int = 1) -> str:
    """
    Remove a product from the shopping cart.

    Args:
        product_id (int): The ID of the product to remove.
    """
    if quantity < 0:
        return "Quantity must be greater than zero"

    if product_id not in cart.items:
        return f"Product with ID {product_id} not found in cart."

    product = find_product_by_id(product_id)
    if not product:
        return f"Product with ID {product_id} not found."

    cart.remove(product_id, quantity)
    return f"Removed '{product['name']}' from cart."


def clear_cart() -> str:
    """
    Clear all items from the shopping cart.
    """
    cart.clear()
    return "Cart has been cleared."


def get_available_categories() -> list[str]:
    """
    Return all products in the product database
    """
    return sorted(
        {
            str(product["category"]).strip().lower()
            for product in PRODUCTS
            if product.get("category")
        }
    )
