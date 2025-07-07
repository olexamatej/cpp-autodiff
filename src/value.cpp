#include "value.hpp"



Value::Value(float data, std::string label): data(data), label(label){}

std::shared_ptr<Value> Value::create(float data, std::string label){
    return std::make_shared<Value>(data, label);
}

// 
std::shared_ptr<Value> Value::operator_plus(std::shared_ptr<Value> &other){
    std::shared_ptr<Value> result = std::make_shared<Value>(this->data + other->data);

    auto self = shared_from_this();

    result->set_operation(
        {self, other},
        [self, other, result]() {
            self->set_grad(self->get_grad() + result->get_grad());
            other->set_grad(other->get_grad() + result->get_grad());
        }
    );
    return result;
}

std::shared_ptr<Value> Value::operator_minus(std::shared_ptr<Value> &other){
    std::shared_ptr<Value> result = std::make_shared<Value>(this->data - other->data);

    auto self = shared_from_this();

    result->set_operation(
        {self, other},
        [self, other, result]() {
            self->set_grad(self->get_grad() + result->get_grad());
            other->set_grad(other->get_grad() - result->get_grad());
        }
    );
    return result;
}

std::shared_ptr<Value> Value::operator_divide(std::shared_ptr<Value> &other){
    std::shared_ptr<Value> result = std::make_shared<Value>(this->data / other->data);

    auto self = shared_from_this();

    result->set_operation(
        {self, other},
        [self, other, result]() {
            self->set_grad(self->get_grad() + result->get_grad() / other->data);
            other->set_grad(other->get_grad() - result->get_grad() * self->data / (other->data * other->data));
        }
    );
    return result;
}

std::shared_ptr<Value> Value::operator_multiply(std::shared_ptr<Value> &other){
    std::shared_ptr<Value> result = std::make_shared<Value>(this->data * other->data);
    auto self = shared_from_this();
    result->set_operation(
        {self, other},
        [self, other, result]() {
            self->set_grad(self->get_grad() + result->get_grad() * other->data);
            other->set_grad(other->get_grad() + result->get_grad() * self->data);
        }
    );
    return result;
}

std::shared_ptr<Value> Value::operator_power(std::shared_ptr<Value> &other){
    std::shared_ptr<Value> result = std::make_shared<Value>(std::pow(this->data, other->data));
    auto self = shared_from_this();

    result->set_operation(
        {self, other},
        [self, other, result](){
            self->set_grad(self->get_grad() + result->get_grad() * other->data * std::pow(self->data, other->data - 1));
            other->set_grad(other->get_grad() + result->get_grad() * std::pow(self->data, other->data) * std::log(self->data));

        }
    );
    return result;
}

std::shared_ptr<Value> Value::exp(){
    std::shared_ptr<Value> result = std::make_shared<Value>(std::exp(this->data));
    auto self = shared_from_this();
    
    result->set_operation(
        {self},
        [self, result]() {
            // d/dx(e^x) = e^x
            self->set_grad(self->get_grad() + result->get_grad() * result->data);
        }
    );
    return result;
}

std::shared_ptr<Value> Value::log(){
    std::shared_ptr<Value> result = std::make_shared<Value>(std::log(this->data));
    auto self = shared_from_this();
    
    result->set_operation(
        {self},
        [self, result]() {
            // d/dx(ln(x)) = 1/x
            self->set_grad(self->get_grad() + result->get_grad() / self->data);
        }
    );
    return result;
}

std::shared_ptr<Value> Value::tanh(){
    std::shared_ptr<Value> result = std::make_shared<Value>(std::tanh(this->data));
    auto self = shared_from_this();
    
    result->set_operation(
        {self},
        [self, result]() {
            // d/dx(tanh(x)) = 1 - tanh²(x)
            self->set_grad(self->get_grad() + result->get_grad() * (1 - result->data * result->data));
        }
    );
    return result;
}

std::shared_ptr<Value> Value::relu(){
    std::shared_ptr<Value> result = std::make_shared<Value>(std::max(0.0f, this->data));
    auto self = shared_from_this();
    
    result->set_operation(
        {self},
        [self, result]() {
            // d/dx(ReLU(x)) = 1 if x > 0, else 0
            self->set_grad(self->get_grad() + result->get_grad() * (self->data > 0 ? 1.0f : 0.0f));
        }
    );
    return result;
}

void Value::set_operation(std::vector<std::shared_ptr<Value>> previous_values, std::function<void()> backward_function){
    previous = previous_values;
    backward_fn = backward_function;
}


void Value::backward(){
    this->grad = 1.0f;
    backward_recursive();
}

void Value::backward_recursive(){
    backward_fn();

    for(auto child : previous){
        child->backward_recursive();
    }
}

