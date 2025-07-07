#include <iostream>
#include <string>
#include <bits/stdc++.h>
#include <memory>

class Value : public std::enable_shared_from_this<Value>
{
private:
    float data;
    float grad = 0.0f;
    std::string label;
    std::vector<std::shared_ptr<Value>> previous;
    std::function<void()> backward_fn = []{};
    void backward_recursive();


public:
    Value(float data, std::string label = "");

    static std::shared_ptr<Value> create(float data, std::string label = "");

    std::shared_ptr<Value> operator_plus(std::shared_ptr<Value> &other);
    std::shared_ptr<Value> operator_minus(std::shared_ptr<Value> &other);
    std::shared_ptr<Value> operator_divide(std::shared_ptr<Value> &other);
    std::shared_ptr<Value> operator_multiply(std::shared_ptr<Value> &other);
    std::shared_ptr<Value> operator_power(std::shared_ptr<Value> &other);  // Fixed: was operator_pow with float
    std::shared_ptr<Value> exp();
    std::shared_ptr<Value> log();
    std::shared_ptr<Value> tanh();
    std::shared_ptr<Value> relu();

    void backward();
    void set_operation(std::vector<std::shared_ptr<Value>> previous_values, std::function<void()> backward_function);

    float get_data() const { return data; }
    float get_grad() const { return grad; }
    void set_grad(float grad) { this->grad = grad; }
    std::vector<std::shared_ptr<Value>> get_prev() const { return previous; }

    void print() const
    {
        std::cout << "Value(" << data << ", grad=" << grad;
        if (!label.empty())
        {
            std::cout << ", label=" << label;
        }
        std::cout << ")" << std::endl;
    }
};