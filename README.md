# gradlexa

A simple C++ backpropagation library for neural networks, inspired by tinygrad. This is a learning project to understand how gradients flow through computational graphs.

## What it does

Automatically computses gradients for neural networks by tracking operations and applying the chain rule.

## Example

```cpp
#include "value.hpp"

// Create values
auto a = Value::create(2.0, "a");
auto b = Value::create(3.0, "b");

// Do math operations
auto c = a->operator_plus(b);      // c = a + b
auto d = c->operator_multiply(a);  // d = c * a

// Compute gradients automatically
d->backward();

// See the results
a->print();  // Shows value and gradient
b->print();
```

## Operations Supported

- Basic math: `+`, `-`, `*`, `/`, `^`
- Activations: `relu()`, `tanh()`, `exp()`, `log()`
- Automatic gradients via `backward()`

## Build & Run

```bash
g++ -std=c++17 src/main.cpp src/value.cpp -o gradlexa
./gradlexa
```

Perfect for learning how neural networks compute gradients!