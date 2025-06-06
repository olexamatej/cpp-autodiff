#include "value.hpp"



Value::Value(float data, std::string label): data(data), label(label){}

std::shared_ptr<Value> Value::create(float data, std::string label){
    return std::make_shared<Value>(data, label);
}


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


void Value::set_operation(std::vector<std::shared_ptr<Value>> previous_values, std::function<void()> backward_function){
    previous = previous_values;
    backward_fn = backward_function;
}


void Value::backward(){
    this->grad = 1.0f;

    std::vector<std::shared_ptr<Value>> topo;
    std::set<std::shared_ptr<Value>> visited;

    

}