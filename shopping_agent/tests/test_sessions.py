from app.session_store import SessionStore


def test_customers_have_seperate_carts():
    store = SessionStore()
    store.add_to_cart("Customer_A", 1, 2)
    store.add_to_cart("Customer_B", 3, 1)
    assert store.view_cart("Customer_A") == {1: 2}
    assert store.view_cart("Customer_B") == {3: 1}
    print("Customer isolation works")


def test_same_customer_keeps_cart():
    store = SessionStore()
    store.add_to_cart("Customer_A", 1)
    store.add_to_cart("Customer_A", 1)
    assert store.view_cart("Customer_A") == {1: 2}
    print("Same customer cart persistence works")
