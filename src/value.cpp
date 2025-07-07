#include "value.hpp"

// Constructor - initialize data and label
Value::Value(float data, std::string label): data(data), label(label){}

// Factory method to create Value wrapped in shared_ptr
std::shared_ptr<Value> Value::create(float data, std::string label){
    return std::make_shared<Value>(data, label);
}

// Addition operation: c = a + b
std::shared_ptr<Value> Value::operator_plus(std::shared_ptr<Value> &other){
    // Forward pass: compute result
    std::shared_ptr<Value> result = std::make_shared<Value>(this->data + other->data);

    auto self = shared_from_this();

    // Set up backward pass: both operands get same gradient
    result->set_operation(
        {self, other},
        [self, other, result]() {
            self->set_grad(self->get_grad() + result->get_grad());
            other->set_grad(other->get_grad() + result->get_grad());
        }
    );
    return result;
}

// Subtraction operation: c = a - b
std::shared_ptr<Value> Value::operator_minus(std::shared_ptr<Value> &other){
    // Forward pass: compute result
    std::shared_ptr<Value> result = std::make_shared<Value>(this->data - other->data);

    auto self = shared_from_this();

    // Set up backward pass: first operand gets +grad, second gets -grad
    result->set_operation(
        {self, other},
        [self, other, result]() {
            self->set_grad(self->get_grad() + result->get_grad());
            other->set_grad(other->get_grad() - result->get_grad());
        }
    );
    return result;
}

// Division operation: c = a / b
std::shared_ptr<Value> Value::operator_divide(std::shared_ptr<Value> &other){
    // Forward pass: compute result
    std::shared_ptr<Value> result = std::make_shared<Value>(this->data / other->data);

    auto self = shared_from_this();

    // Set up backward pass: apply quotient rule derivatives
    result->set_operation(
        {self, other},
        [self, other, result]() {
            // d/da(a/b) = 1/b
            self->set_grad(self->get_grad() + result->get_grad() / other->data);
            // d/db(a/b) = -a/b²
            other->set_grad(other->get_grad() - result->get_grad() * self->data / (other->data * other->data));
        }
    );
    return result;
}

// Multiplication operation: c = a * b
std::shared_ptr<Value> Value::operator_multiply(std::shared_ptr<Value> &other){
    // Forward pass: compute result
    std::shared_ptr<Value> result = std::make_shared<Value>(this->data * other->data);
    auto self = shared_from_this();
    
    // Set up backward pass: apply product rule derivatives
    result->set_operation(
        {self, other},
        [self, other, result]() {
            // d/da(a*b) = b
            self->set_grad(self->get_grad() + result->get_grad() * other->data);
            // d/db(a*b) = a
            other->set_grad(other->get_grad() + result->get_grad() * self->data);
        }
    );
    return result;
}

// Power operation: c = a^b
std::shared_ptr<Value> Value::operator_power(std::shared_ptr<Value> &other){
    // Forward pass: compute result
    std::shared_ptr<Value> result = std::make_shared<Value>(std::pow(this->data, other->data));
    auto self = shared_from_this();

    // Set up backward pass: apply power rule derivatives
    result->set_operation(
        {self, other},
        [self, other, result](){
            // d/da(a^b) = b * a^(b-1)
            self->set_grad(self->get_grad() + result->get_grad() * other->data * std::pow(self->data, other->data - 1));
            // d/db(a^b) = a^b * ln(a)
            other->set_grad(other->get_grad() + result->get_grad() * std::pow(self->data, other->data) * std::log(self->data));
        }
    );
    return result;
}

// Exponential function: c = e^a
std::shared_ptr<Value> Value::exp(){
    // Forward pass: compute result
    std::shared_ptr<Value> result = std::make_shared<Value>(std::exp(this->data));
    auto self = shared_from_this();
    
    // Set up backward pass: d/dx(e^x) = e^x
    result->set_operation(
        {self},
        [self, result]() {
            self->set_grad(self->get_grad() + result->get_grad() * result->data);
        }
    );
    return result;
}

// Natural logarithm: c = ln(a)
std::shared_ptr<Value> Value::log(){
    // Forward pass: compute result
    std::shared_ptr<Value> result = std::make_shared<Value>(std::log(this->data));
    auto self = shared_from_this();
    
    // Set up backward pass: d/dx(ln(x)) = 1/x
    result->set_operation(
        {self},
        [self, result]() {
            self->set_grad(self->get_grad() + result->get_grad() / self->data);
        }
    );
    return result;
}

// Hyperbolic tangent activation: c = tanh(a)
std::shared_ptr<Value> Value::tanh(){
    // Forward pass: compute result
    std::shared_ptr<Value> result = std::make_shared<Value>(std::tanh(this->data));
    auto self = shared_from_this();
    
    // Set up backward pass: d/dx(tanh(x)) = 1 - tanh^2(x)
    result->set_operation(
        {self},
        [self, result]() {
            self->set_grad(self->get_grad() + result->get_grad() * (1 - result->data * result->data));
        }
    );
    return result;
}

// ReLU activation: c = max(0, a)
std::shared_ptr<Value> Value::relu(){
    // Forward pass: compute result
    std::shared_ptr<Value> result = std::make_shared<Value>(std::max(0.0f, this->data));
    auto self = shared_from_this();
    
    // Set up backward pass: d/dx(ReLU(x)) = 1 if x > 0, else 0
    result->set_operation(
        {self},
        [self, result]() {
            self->set_grad(self->get_grad() + result->get_grad() * (self->data > 0 ? 1.0f : 0.0f));
        }
    );
    return result;
}

// Store parent nodes and backward function for this operation
void Value::set_operation(std::vector<std::shared_ptr<Value>> previous_values, std::function<void()> backward_function){
    previous = previous_values;
    backward_fn = backward_function;
}

// Start backpropagation from this node
void Value::backward(){
    this->grad = 1.0f;  // Set output gradient to 1.0
    backward_recursive();
}

// Recursively apply gradients through the computational graph
void Value::backward_recursive(){
    backward_fn();  // Apply this node's gradient function

    // Recursively call backward on all parent nodes
    for(auto child : previous){
        child->backward_recursive();
    }
}

