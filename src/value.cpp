#include "value.hpp"



Value::Value(float data, std::string label): data(data), label(label){}

std::shared_ptr<Value> Value::create(float data, std::string label){
    return std::make_shared<Value>(data, label);
}


std::shared_ptr<Value> Value::operator_plus(std::shared_ptr<Value> &other){
    std::shared_ptr<Value> result = std::make_shared<Value>(this->data + other->data);
    return result;
}

std::shared_ptr<Value> Value::operator_minus(std::shared_ptr<Value> &other){
    std::shared_ptr<Value> result = std::make_shared<Value>(this->data - other->data);
    return result;
}

std::shared_ptr<Value> Value::operator_divide(std::shared_ptr<Value> &other){
    std::shared_ptr<Value> result = std::make_shared<Value>(this->data / other->data);
    return result;
}

std::shared_ptr<Value> Value::operator_multiply(std::shared_ptr<Value> &other){
    std::shared_ptr<Value> result = std::make_shared<Value>(this->data * other->data);
    return result;
}

void Value::set_operation(std::vector<std::shared_ptr<Value>> previous_values, std::function<void()> backward_function){
    previous = previous_values;
    backward_fn = backward_function;
}

