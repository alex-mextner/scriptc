// A recursive union that reaches itself through a Set must keep every arm in
// the supported collection-key domain. A URL arm is outside that domain, so
// held in a class field the union is refused by name at the field.
type Bag = URL | Set<Bag>;

class Shelf {
  top: Bag = new URL("https://example.com");
}

const shelf = new Shelf();
console.log(typeof shelf.top);
