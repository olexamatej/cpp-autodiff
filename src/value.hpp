#include <iostream>
#include <string>
#include <bits/stdc++.h>
#include <memory>

/**
 * Value class for automatic differentiation
 * 
 * Represents a scalar value in a computational graph and tracks gradients
 * for automatic differentiation (backpropagation).
 */
class Value : public std::enable_shared_from_this<Value>
{
private:
    float data;                                   // Scalar value
    float grad = 0.0f;                            // Gradient for backpropagation
    std::string label;                            // Label for debugging
    std::vector<std::shared_ptr<Value>> previous; // Parent nodes in computation graph
    std::function<void()> backward_fn = []{};     // Function for gradient computation
    void backward_recursive();                    // Helper for backpropagation


public:
    /**
     * Constructor
     * @param data Scalar value
     * @param label Optional label
     */
    Value(float data, std::string label = "");

    /**
     * Factory method to create Value instances
     * @param data Scalar value
     * @param label Optional label
     * @return Shared pointer to new Value
     */
    static std::shared_ptr<Value> create(float data, std::string label = "");

    // Math operations that build the computational graph
    std::shared_ptr<Value> operator_plus(std::shared_ptr<Value> &other);      // Addition
    std::shared_ptr<Value> operator_minus(std::shared_ptr<Value> &other);     // Subtraction
    std::shared_ptr<Value> operator_divide(std::shared_ptr<Value> &other);    // Division
    std::shared_ptr<Value> operator_multiply(std::shared_ptr<Value> &other);  // Multiplication
    std::shared_ptr<Value> operator_power(std::shared_ptr<Value> &other);     // Power operation
    std::shared_ptr<Value> exp();     // Exponential function
    std::shared_ptr<Value> log();     // Natural logarithm
    std::shared_ptr<Value> tanh();    // Hyperbolic tangent
    std::shared_ptr<Value> relu();    // ReLU activation

    /**
     * Starts backpropagation from this node
     */
    void backward();
    
    /**
     * Sets operation details for this node
     * @param previous_values Parent nodes
     * @param backward_function
 The callback for the backward pass.
     */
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
