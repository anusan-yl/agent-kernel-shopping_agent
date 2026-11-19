from dataclasses import dataclass, field


@dataclass
class ShoppingCart:
    items: dict[int, int] = field(default_factory=dict)

    def add(self, product_id: int, quantity: int = 1):
        if quantity <= 0:
            raise ValueError("Quantity must be greater than zero.")
        self.items[product_id] = self.items.get(product_id, 0) + quantity

    def remove(self, product_id: int, quantity: int = 1):
        if product_id not in self.items:
            raise ValueError("Product not in cart.")
        if product_id not in self.items:
            raise ValueError("Product not in card")
        if quantity >= self.items[product_id]:
            del self.items[product_id]
        else:
            self.items[product_id] -= quantity

    def clear(self):
        self.items.clear()
