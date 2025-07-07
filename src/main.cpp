#include "value.hpp"


int main() {
    std::shared_ptr<Value> a = Value::create(2.0, "a");
    std::shared_ptr<Value> b = Value::create(3.0, "b");

    std::shared_ptr<Value> c = a->operator_plus(b);  // c = a + b = 5
    std::shared_ptr<Value> d = c->operator_multiply(a);  // d = c * a = 10

    d->backward();  // Compute gradients

    a->print(); 
    b->print();  
    c->print(); 
    
    // Print all values
    a->print();
    b->print();
    c->print();
    
    return 0;
}