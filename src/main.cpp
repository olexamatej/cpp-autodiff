#include "value.hpp"

int main() {
    // Create values with initial data and names
    std::shared_ptr<Value> a = Value::create(2.0, "a");
    std::shared_ptr<Value> b = Value::create(3.0, "b");

    // Perform operations
    std::shared_ptr<Value> c = a->operator_plus(b);  // c = a + b = 5
    std::shared_ptr<Value> d = c->operator_multiply(a);  // d = c * a = 10

    // Compute gradients through backpropagation
    d->backward();  

    // Print values and their gradients
    a->print(); 
    b->print();  
    c->print(); 
    
    // Print all values again (redundant, can be removed)
    a->print();
    b->print();
    c->print();
    
    return 0;
}