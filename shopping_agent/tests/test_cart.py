from shopping_agent.app.cart import ShoppingCart


def test_add_product():
    cart = ShoppingCart()
    cart.add(1, 2)
    assert cart.items[1] == 2


def remove_product():
    cart = ShoppingCart()
    cart.add(1, 2)
    cart.remove(1, 1)
    assert cart.items[1] == 1


def test_clear_cart():
    cart = ShoppingCart()
    cart.add(1, 2)
    cart.clear()
    assert len(cart.items) == 0
