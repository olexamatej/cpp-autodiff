#include "value.hpp"


int main() {
    // Create values with labels
    std::shared_ptr<Value> a = Value::create(2.0, "a");
    std::shared_ptr<Value>  b = Value::create(3.0, "b");
    
    std::shared_ptr<Value> c = Value::create(a->get_data() + b->get_data(), "c");
    
    // c->set_operation(
    //     {a, b},
    //     [a, b, c]() {
    //         a->set_grad(a->get_grad() + c->get_grad());
    //         b->set_grad(b->get_grad() + c->get_grad());
    //     }
    // );
    
    // Print all values
    a->print();
    b->print();
    c->print();
    
    return 0;
}